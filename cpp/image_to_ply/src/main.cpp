#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <regex>
#include <sstream>
#include <string>

namespace {

bool readJsonDouble(const std::string& text, const char* key, double* out) {
  std::string pat = std::string("\"") + key + "\"\\s*:\\s*([-+0-9.eE]+)";
  std::regex re(pat);
  std::smatch m;
  if (!std::regex_search(text, m, re)) {
    return false;
  }
  *out = std::stod(m[1].str());
  return true;
}

std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Cannot open file: " + path);
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::cerr
        << "Usage:\n  image_to_ply --input <depth.png> --meta <meta.json> --out <cloud.ply> \\\n"
        << "    [--sor-mean-k 50] [--sor-stddev 1.0] [--skip-sor]\n"
        << "Meta JSON must include: z_near_m, z_far_m, fx, fy, cx, cy, width, height\n";
    return 1;
  }

  std::string inPath, metaPath, outPath;
  int meanK = 50;
  double stddevMul = 1.0;
  bool skipSor = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value after " + a);
      }
      return argv[++i];
    };
    if (a == "--input") {
      inPath = next();
    } else if (a == "--meta") {
      metaPath = next();
    } else if (a == "--out") {
      outPath = next();
    } else if (a == "--sor-mean-k") {
      meanK = std::stoi(next());
    } else if (a == "--sor-stddev") {
      stddevMul = std::stod(next());
    } else if (a == "--skip-sor") {
      skipSor = true;
    }
  }

  if (inPath.empty() || metaPath.empty() || outPath.empty()) {
    std::cerr << "Missing --input, --meta, or --out\n";
    return 1;
  }

  std::string metaText = readFile(metaPath);
  double z_near = 0, z_far = 0, fx = 0, fy = 0, cx = 0, cy = 0;
  double width = 0, height = 0;
  if (!readJsonDouble(metaText, "z_near_m", &z_near) || !readJsonDouble(metaText, "z_far_m", &z_far) ||
      !readJsonDouble(metaText, "fx", &fx) || !readJsonDouble(metaText, "fy", &fy) ||
      !readJsonDouble(metaText, "cx", &cx) || !readJsonDouble(metaText, "cy", &cy) ||
      !readJsonDouble(metaText, "width", &width) || !readJsonDouble(metaText, "height", &height)) {
    std::cerr << "Failed to parse required fields from meta JSON\n";
    return 1;
  }

  if (z_far <= z_near || fx <= 0 || fy <= 0) {
    std::cerr << "Invalid meta (z range or intrinsics)\n";
    return 1;
  }

  cv::Mat bgr = cv::imread(inPath, cv::IMREAD_UNCHANGED);
  if (bgr.empty()) {
    std::cerr << "Failed to read image: " << inPath << "\n";
    return 1;
  }

  cv::Mat gray;
  if (bgr.channels() == 3 || bgr.channels() == 4) {
    cv::cvtColor(bgr, gray, bgr.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
  } else {
    gray = bgr;
  }

  if (gray.depth() != CV_16U) {
    std::cerr << "Expected 16-bit depth PNG\n";
    return 1;
  }

  if (gray.rows != static_cast<int>(height) || gray.cols != static_cast<int>(width)) {
    std::cerr << "Image size " << gray.cols << "x" << gray.rows << " does not match meta width/height\n";
    return 1;
  }

  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
  cloud->reserve(static_cast<size_t>(gray.rows * gray.cols));

  for (int v = 0; v < gray.rows; ++v) {
    const uint16_t* row = gray.ptr<uint16_t>(v);
    for (int u = 0; u < gray.cols; ++u) {
      const uint16_t p = row[u];
      if (p == 0) {
        continue;
      }
      const double zn = static_cast<double>(p) / 65535.0;
      const double z = z_near + zn * (z_far - z_near);
      if (!std::isfinite(z) || z <= 0) {
        continue;
      }
      const double uc = static_cast<double>(u) + 0.5;
      const double vc = static_cast<double>(v) + 0.5;
      const double x = (uc - cx) * z / fx;
      const double y = (vc - cy) * z / fy;
      pcl::PointXYZ pt;
      pt.x = static_cast<float>(x);
      pt.y = static_cast<float>(y);
      pt.z = static_cast<float>(z);
      cloud->push_back(pt);
    }
  }

  pcl::PointCloud<pcl::PointXYZ>::Ptr filtered = cloud;
  if (!skipSor && cloud->size() > static_cast<size_t>(meanK)) {
    pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
    sor.setInputCloud(cloud);
    sor.setMeanK(meanK);
    sor.setStddevMulThresh(stddevMul);
    pcl::PointCloud<pcl::PointXYZ>::Ptr tmp(new pcl::PointCloud<pcl::PointXYZ>);
    sor.filter(*tmp);
    filtered = tmp;
  }

  if (pcl::io::savePLYFileBinary(outPath, *filtered) != 0) {
    std::cerr << "Failed to write PLY: " << outPath << "\n";
    return 1;
  }

  std::cout << "Wrote " << outPath << " (" << filtered->size() << " points)\n";
  return 0;
}
