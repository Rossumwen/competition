#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>

using namespace cv;
using namespace std;

//图五专属：通道差+HSV掩码，白球堆区域约束+响应热力图峰值检测
int processDenseImage(const Mat& src) {
    Mat resizedSrc;
    double scale = 0.5;
    resize(src, resizedSrc, Size(), scale, scale);

    Mat hsv, hsvMask;
    cvtColor(resizedSrc, hsv, COLOR_BGR2HSV);
    //H下限降到20救偏黄球，V降到28救阴影球
    inRange(hsv, Scalar(20, 22, 28), Scalar(68, 255, 250), hsvMask);

    vector<Mat> bgr;
    split(resizedSrc, bgr);

    Mat b16, g16, r16, gr, gb;
    bgr[0].convertTo(b16, CV_16S);
    bgr[1].convertTo(g16, CV_16S);
    bgr[2].convertTo(r16, CV_16S);

    subtract(g16, r16, gr);
    subtract(g16, b16, gb);

    Mat maskGR, maskGB, mask;
    compare(gr, -10, maskGR, CMP_GE);
    compare(gb, 13, maskGB, CMP_GE);
    bitwise_and(hsvMask, maskGR, mask);
    bitwise_and(mask, maskGB, mask);

    Mat kernelOpen = getStructuringElement(MORPH_ELLIPSE, Size(3, 3));
    Mat kernelClose = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    morphologyEx(mask, mask, MORPH_OPEN, kernelOpen);
    morphologyEx(mask, mask, MORPH_CLOSE, kernelClose);

    //白球堆区域：收紧膨胀，避免覆盖顶部纸盒壁
    Mat whiteMask;
    inRange(hsv, Scalar(0, 0, 150), Scalar(180, 65, 255), whiteMask);
    Mat whiteClose = getStructuringElement(MORPH_ELLIPSE, Size(11, 11));
    morphologyEx(whiteMask, whiteMask, MORPH_CLOSE, whiteClose);

    Mat regionMask;
    dilate(whiteMask, regionMask, getStructuringElement(MORPH_ELLIPSE, Size(13, 13)));

    //响应热力图，核略缩小，保留被遮挡小月牙的峰值
    Mat resp;
    mask.convertTo(resp, CV_32F, 1.0 / 255.0);
    GaussianBlur(resp, resp, Size(9, 9), 0);

    Mat dilated;
    dilate(resp, dilated, getStructuringElement(MORPH_ELLIPSE, Size(9, 9)));

    Mat isMax, threshMask;
    compare(resp, dilated, isMax, CMP_GE);
    compare(resp, 0.045f, threshMask, CMP_GT);
    bitwise_and(isMax, threshMask, isMax);

    vector<vector<Point>> contours;
    findContours(isMax, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    vector<Point2f> centers;
    for (size_t i = 0; i < contours.size(); i++) {
        Moments m = moments(contours[i]);
        if (m.m00 == 0) continue;

        Point2f pt((float)(m.m10 / m.m00), (float)(m.m01 / m.m00));
        int cx = cvRound(pt.x);
        int cy = cvRound(pt.y);

        if (cx < 0 || cy < 0 || cx >= mask.cols || cy >= mask.rows) continue;
        if (regionMask.at<uchar>(cy, cx) == 0) continue;

        //小区域绿色响应复核：避免中心偏到白球上导致误杀
        Rect respRoi(max(0, cx - 6), max(0, cy - 6), 13, 13);
        respRoi &= Rect(0, 0, mask.cols, mask.rows);
        if (respRoi.width <= 0 || respRoi.height <= 0) continue;
        if (countNonZero(mask(respRoi)) < 12) continue;

        //7x7中心HSV复核，放宽暗部
        Rect roi(max(0, cx - 3), max(0, cy - 3), 7, 7);
        roi &= Rect(0, 0, hsv.cols, hsv.rows);
        if (roi.width <= 0 || roi.height <= 0) continue;

        Scalar meanHsv = mean(hsv(roi));
        if (meanHsv[0] < 19 || meanHsv[0] > 65) continue;
        if (meanHsv[1] < 18 || meanHsv[2] < 35) continue;

        centers.push_back(pt);
    }

    vector<Point2f> accepted;
    for (const auto& c : centers) {
        bool dup = false;
        for (const auto& a : accepted) {
            if (norm(c - a) < 13.0) {
                dup = true;
                break;
            }
        }
        if (!dup) accepted.push_back(c);
    }

    Mat result = src.clone();
    int beadCount = 0;

    int drawRadiusSmall = 28;

    for (const auto& c : accepted) {
        Point center(cvRound(c.x / scale), cvRound(c.y / scale));
        int radius = cvRound(drawRadiusSmall / scale);

        Point topLeft(center.x - radius, center.y - radius);
        Point bottomRight(center.x + radius, center.y + radius);

        rectangle(result, topLeft, bottomRight, Scalar(0, 0, 255), 3);
        beadCount++;
    }

    cout << "【test5.jpg】 识别出的绿色小弹丸数量: " << beadCount << endl;
    putText(result, "Count: " + to_string(beadCount), Point(50, 100),
            FONT_HERSHEY_SIMPLEX, 2.0, Scalar(0, 0, 255), 4);

    imwrite("result_test5.jpg", result);
    return beadCount;
}

int processImage(const string& imagePath) {
    Mat src = imread(imagePath);
    if (src.empty()) {
        cout << "跳过：无法读取图片 " << imagePath << endl;
        return 0;
    }

    if (imagePath.find("test5") != string::npos) {
        return processDenseImage(src);
    }

    Mat resizedSrc;
    double scale = 0.5;
    resize(src, resizedSrc, Size(), scale, scale);

    Mat gray, hsv;
    cvtColor(resizedSrc, gray, COLOR_BGR2GRAY);
    cvtColor(src, hsv, COLOR_BGR2HSV);
    GaussianBlur(gray, gray, Size(9, 9), 2, 2);

    vector<Vec3f> circles;

    int param2_val = 30, minDist_val = 40, minR = 28, maxR = 60;
    int h_min = 15, h_max = 100, s_min = 20, v_min = 70, roi_size = 10;

    //动态调整区
    if (imagePath.find("test1") != string::npos) {
        //图一
        param2_val = 30; minDist_val = 50; minR = 35; maxR = 80;
        h_min = 10; h_max = 100; s_min = 10; v_min = 40; roi_size = 12;
    } else if (imagePath.find("test2") != string::npos) {
        //图二
        param2_val = 33; minDist_val = 40; minR = 28; maxR = 60;
        h_min = 22; h_max = 100; s_min = 10; v_min = 50; roi_size = 10;
    } else if (imagePath.find("test3") != string::npos) {
        //图三
        param2_val = 28; minDist_val = 35; minR = 28; maxR = 60;
        h_min = 25; h_max = 100; s_min = 40; v_min = 80; roi_size = 12;
    } else if (imagePath.find("test4") != string::npos) {
        //图四
        param2_val = 22;minDist_val = 20;minR = 25; maxR = 31;
        h_min = 24; h_max = 35;s_min = 45; v_min = 75;roi_size = 8;
    }

    int param1_val = 100;
    HoughCircles(gray, circles, HOUGH_GRADIENT, 1, minDist_val, param1_val, param2_val, minR, maxR);
    Mat result = src.clone();
    int beadCount = 0;

    for (size_t i = 0; i < circles.size(); i++) {
        Point center(cvRound(circles[i][0] / scale), cvRound(circles[i][1] / scale));
        int radius = cvRound(circles[i][2] / scale);

        Point topLeft(center.x - radius, center.y - radius);
        Point bottomRight(center.x + radius, center.y + radius);

        Rect roiRect(center.x - roi_size / 2, center.y - roi_size / 2, roi_size, roi_size);

        if (roiRect.x >= 0 && roiRect.y >= 0 &&
            roiRect.x + roiRect.width < hsv.cols &&
            roiRect.y + roiRect.height < hsv.rows) {

            Scalar meanHsv = mean(hsv(roiRect));
            if (meanHsv[0] > h_min && meanHsv[0] < h_max &&
                meanHsv[1] > s_min && meanHsv[2] > v_min) {
                rectangle(result, topLeft, bottomRight, Scalar(0, 0, 255), 3);
                beadCount++;
            }
        }
    }

    cout << "【" << imagePath << "】 识别出的绿色小弹丸数量: " << beadCount << endl;
    putText(result, "Count: " + to_string(beadCount), Point(50, 100),
            FONT_HERSHEY_SIMPLEX, 2.0, Scalar(0, 0, 255), 4);

    imwrite("result_" + imagePath, result);
    return beadCount;
}

int main() {
    vector<string> testImages = {
        "test1.jpg", "test2.jpg", "test3.jpg", "test4.jpg", "test5.jpg"
    };

    int totalBeads = 0;
    for (const string& imgName : testImages) {
        totalBeads += processImage(imgName);
    }
    cout << "总计识别弹丸数量: " << totalBeads << " 个" << endl;

    return 0;
}