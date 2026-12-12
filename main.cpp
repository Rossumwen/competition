#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;

int main() {
    string imagePath = "test1.jpg"; 
    Mat src = imread(imagePath);
    if (src.empty()) {
        return -1;
    }

    Mat resizedSrc;
    double scale = 0.5; 
    resize(src, resizedSrc, Size(), scale, scale);

    Mat gray, hsv;
    cvtColor(resizedSrc, gray, COLOR_BGR2GRAY);
    cvtColor(resizedSrc, hsv, COLOR_BGR2HSV);

    GaussianBlur(gray, gray, Size(9, 9), 2, 2);

    vector<Vec3f> circles;
    HoughCircles(gray, circles, HOUGH_GRADIENT, 1, 40, 100, 30, 25, 60);

    Mat result = src.clone(); 
    int beadCount = 0;

    cout << "缩小图上找出的候选圆数量: " << circles.size() << endl;

    for (size_t i = 0; i < circles.size(); i++) {
        Point center(cvRound(circles[i][0] / scale), cvRound(circles[i][1] / scale));
        int radius = cvRound(circles[i][2] / scale);

        Point topLeft(center.x - radius, center.y - radius);
        Point bottomRight(center.x + radius, center.y + radius);

        /* 
        Rect roiRect(center.x - 10, center.y - 10, 20, 20);
        if (roiRect.x >= 0 && roiRect.y >= 0 && roiRect.x + roiRect.width < hsv.cols && roiRect.y + roiRect.height < hsv.rows) {
            Scalar meanHsv = mean(hsv(roiRect));
            if (meanHsv[0] > 10 && meanHsv[0] < 100 && meanHsv[1] > 20) {
                rectangle(result, topLeft, bottomRight, Scalar(0, 0, 255), 3);
                beadCount++;
            }
        }
        */

        rectangle(result, topLeft, bottomRight, Scalar(0, 0, 255), 3);
        beadCount++;
    }

    cout << "最终识别出的绿色小弹丸数量: " << beadCount << endl;
    
    putText(result, "Count: " + to_string(beadCount), Point(50, 100), 
            FONT_HERSHEY_SIMPLEX, 2.0, Scalar(0, 0, 255), 4);

    imwrite("result1.jpg", result);
    cout << "结果图已保存至 final_hough_test1.jpg" << endl;

    return 0;
}