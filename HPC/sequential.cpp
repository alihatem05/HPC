#include "common.h"
#include <fstream>

using namespace hp;
using namespace std;

int main(int argc, char** argv)
{
    Args a = parseArgs(argc, argv, false);
    validateKernelSize(a.N);
    initOpenCV();

    const Kernel K = makeKernel(a.N);
    const fs::path outDir = a.out / ("output_seq_k" + to_string(a.N));
    fs::create_directories(outDir);

    const vector<fs::path> files = listImages(a.in);
    if (files.empty()) { cout << "No images in " << a.in << endl; return -1; }

    ofstream csv(outDir / "results.csv");
    csv << "image,width,height,time_ms\n";
    cout << "=============================\n"
        << "SEQUENTIAL PROCESSING (kernel " << a.N << "x" << a.N << ")\n"
        << "=============================" << endl;

    double totalFilter = 0;
    const auto start = Clock::now();

    for (const auto& file : files) {
        cv::Mat image;
        vector<cv::Mat> channels;
        if (!loadYCrCb(file, image, channels)) {
            cout << "Could not load, skipping: " << file.string() << endl;
            continue;
        }
        const int rows = image.rows, cols = image.cols;
        cv::Mat highPass(rows, cols, CV_8UC1), sharpY(rows, cols, CV_8UC1);

        const auto t0 = Clock::now();
        highpassRows(channels[0].data, 0, rows, cols, K, 0, rows, highPass.data, sharpY.data);
        const double ms = msSince(t0);
        totalFilter += ms;

        saveOutputs(outDir, file.stem().string(), channels, highPass, sharpY);

        cout << file.filename().string() << "  " << cols << "x" << rows << "  (" << ms << " ms)\n";
        csv << file.filename().string() << "," << cols << "," << rows << "," << ms << "\n";
    }

    const double entire = msSince(start);
    csv << "TOTAL_FILTER_ONLY,,," << totalFilter << "\n";
    csv << "TOTAL_ENTIRE_PROCESS,,," << entire << "\n";
    cout << "Total filter time (sum of per-image times): " << totalFilter << " ms.\n"
        << "Total entire-process time (I/O + filter):     " << entire << " ms." << endl;
    return 0;
}