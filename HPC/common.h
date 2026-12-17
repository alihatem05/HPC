#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#ifdef _MSC_VER
#define HP_NOINLINE __declspec(noinline)
#else
#define HP_NOINLINE __attribute__((noinline))
#endif

namespace hp {
    namespace fs = std::filesystem;
    using Clock = std::chrono::steady_clock;

    struct Args {
        int N = 3;
        int workers = 0;
        fs::path in = "images";
        fs::path out = ".";
    };

    inline Args parseArgs(int argc, char** argv, bool wantWorkers)
    {
        Args a;
        int pos = 0;
        for (int i = 1; i < argc; i++) {
            std::string s = argv[i];
            if (s.rfind("--in=", 0) == 0) a.in = s.substr(5);
            else if (s.rfind("--out=", 0) == 0) a.out = s.substr(6);
            else {
                if (pos == 0) a.N = std::atoi(s.c_str());
                else if (pos == 1 && wantWorkers) a.workers = std::atoi(s.c_str());
                pos++;
            }
        }
        return a;
    }

    inline void validateKernelSize(int N)
    {
        if (N < 3 || N % 2 == 0 || N > 101) {
            std::cerr << "Invalid kernel size " << N << " (must be odd, 3..101)" << std::endl;
            std::exit(-1);
        }
    }

    inline void initOpenCV()
    {
        cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);
        cv::setNumThreads(1);
    }

    struct Kernel {
        int N = 3, half = 1;
        std::vector<int> dy, dx, w;
    };

    inline Kernel makeKernel(int N)
    {
        Kernel k;
        k.N = N;
        k.half = N / 2;
        int neighbours = 0;
        for (int y = -k.half; y <= k.half; y++)
            for (int x = -k.half; x <= k.half; x++)
                if ((x != 0 || y != 0) && std::abs(x) + std::abs(y) <= k.half) {
                    k.dy.push_back(y);
                    k.dx.push_back(x);
                    k.w.push_back(-1);
                    neighbours++;
                }
        k.dy.push_back(0);
        k.dx.push_back(0);
        k.w.push_back(neighbours);
        return k;
    }

    inline uint8_t cap(int v) { return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v); }

    HP_NOINLINE inline void highpassRows(const uint8_t* src, int firstRow, int totalRows, int cols,
        const Kernel& k, int y0, int y1, uint8_t* hp, uint8_t* sharp)
    {
        std::vector<int> acc(cols);
        const int nTaps = (int)k.w.size();
        for (int y = y0; y < y1; y++) {
            std::fill(acc.begin(), acc.end(), 0);
            for (int t = 0; t < nTaps; t++) {
                const int gy = std::min(std::max(y + k.dy[t], 0), totalRows - 1) - firstRow;
                const uint8_t* r = src + (size_t)gy * cols;
                const int dx = k.dx[t], w = k.w[t];
                const int xs = std::max(0, -dx), xe = std::min(cols, cols - dx);
                for (int x = xs; x < xe; x++) acc[x] += w * r[x + dx];
                for (int x = 0; x < xs && x < cols; x++) acc[x] += w * r[0];
                for (int x = std::max(xe, 0); x < cols; x++) acc[x] += w * r[cols - 1];
            }
            const uint8_t* c = src + (size_t)(y - firstRow) * cols;
            uint8_t* h = hp + (size_t)(y - y0) * cols;
            uint8_t* s = sharp + (size_t)(y - y0) * cols;
            for (int x = 0; x < cols; x++) {
                const int v = acc[x];
                h[x] = cap(std::abs(v));
                s[x] = cap((int)c[x] + v);
            }
        }
    }

    inline std::vector<fs::path> listImages(const fs::path& dir)
    {
        std::vector<fs::path> files;
        for (const auto& f : fs::directory_iterator(dir))
            if (f.is_regular_file()) files.push_back(f.path());
        std::sort(files.begin(), files.end());
        return files;
    }

    inline bool loadYCrCb(const fs::path& file, cv::Mat& image, std::vector<cv::Mat>& channels)
    {
        image = cv::imread(file.string(), cv::IMREAD_COLOR);
        if (image.empty()) return false;
        cv::Mat ycrcb;
        cv::cvtColor(image, ycrcb, cv::COLOR_BGR2YCrCb);
        cv::split(ycrcb, channels);
        return true;
    }

    inline void saveOutputs(const fs::path& dir, const std::string& stem,
        std::vector<cv::Mat> channels, const cv::Mat& highPass, const cv::Mat& sharpY)
    {
        channels[0] = sharpY;
        cv::Mat merged, sharpened;
        cv::merge(channels, merged);
        cv::cvtColor(merged, sharpened, cv::COLOR_YCrCb2BGR);
        const std::vector<int> params = { cv::IMWRITE_PNG_COMPRESSION, 1 };
        cv::imwrite((dir / (stem + "_highpass.png")).string(), highPass, params);
        cv::imwrite((dir / (stem + "_sharpened.png")).string(), sharpened, params);
    }

    inline double msSince(Clock::time_point t0)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
}
