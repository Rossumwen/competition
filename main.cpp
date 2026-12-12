#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>

using namespace cv;
using namespace std;

int main() {
    string imagePath = "test1.jpg";
    Mat src = imread(imagePath);
    if (src.empty()) {
        cout << "无法读取图片: " << imagePath << endl;
        return -1;
    }

    Mat hsv, mask;

    GaussianBlur(src, src, Size(5,5), 0);
    cvtColor(src, hsv, COLOR_BGR2HSV);

    Scalar lowerGreen(30,30,30);
    Scalar upperGreen(85, 255, 255);
    inRange(hsv, lowerGreen, upperGreen, mask);

    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    morphologyEx(mask, mask, MORPH_OPEN, kernel);
    morphologyEx(mask, mask, MORPH_CLOSE, kernel);

    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(mask, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    Mat result = src.clone();
    int beadCount = 0;

    for (size_t i = 0; i < contours.size(); i++) {
        double area = contourArea(contours[i]);
        
        if (area < 6000 || area > 30000) continue; 

        double perimeter = arcLength(contours[i], true);
        double circularity = 4 * CV_PI * area / (perimeter * perimeter);
        
        if (circularity < 0.1) continue; 

        Rect boundingRect = cv::boundingRect(contours[i]);
        rectangle(result, boundingRect, Scalar(0, 0, 255), 2);

        beadCount++;
    }

    cout << "识别出的绿色小弹丸数量: " << beadCount << endl;
    
    putText(result, "Count: " + to_string(beadCount), Point(20, 40), 
            FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 255), 2);

    string savePathMask = "result_mark_" + imagePath;
    string savePathResult = "result_final_" + imagePath;
    
    imwrite(savePathMask, mask);
    imwrite(savePathResult, result);
    
    cout << "掩码图已保存至: " << savePathMask << endl;
    cout << "识别结果图已保存至: " << savePathResult << endl;

    return 0;
}