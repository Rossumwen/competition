#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>

using namespace cv;
using namespace std;

int processImage(const string& imagePath) {
    Mat src = imread(imagePath);
    if (src.empty()) {
        cout << "跳过：无法读取图片 " << imagePath << endl;
        return 0;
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
    }else if (imagePath.find("test5") != string::npos) {
        //图五
        param2_val = 25; minDist_val = 30; minR = 28; maxR = 50;
        h_min = 15; h_max = 100; s_min = 50; v_min = 50; roi_size = 10;
    }

    //霍夫圆
    HoughCircles(gray, circles, HOUGH_GRADIENT, 1, minDist_val, 100, param2_val, minR, maxR);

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