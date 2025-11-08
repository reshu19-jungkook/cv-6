import argparse
import cv2
import numpy as np
import sys


def nothing(x):
    pass


def create_hsv_trackbars(window_name):
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.createTrackbar('H_low', window_name, 90, 179, nothing)
    cv2.createTrackbar('H_high', window_name, 130, 179, nothing)
    cv2.createTrackbar('S_low', window_name, 80, 255, nothing)
    cv2.createTrackbar('S_high', window_name, 255, 255, nothing)
    cv2.createTrackbar('V_low', window_name, 50, 255, nothing)
    cv2.createTrackbar('V_high', window_name, 255, 255, nothing)
    cv2.createTrackbar('MinArea', window_name, 300, 20000, nothing)


def get_trackbar_values(window_name):
    h_low = cv2.getTrackbarPos('H_low', window_name)
    h_high = cv2.getTrackbarPos('H_high', window_name)
    s_low = cv2.getTrackbarPos('S_low', window_name)
    s_high = cv2.getTrackbarPos('S_high', window_name)
    v_low = cv2.getTrackbarPos('V_low', window_name)
    v_high = cv2.getTrackbarPos('V_high', window_name)
    min_area = cv2.getTrackbarPos('MinArea', window_name)
    lower = np.array([h_low, s_low, v_low])
    upper = np.array([h_high, s_high, v_high])
    return lower, upper, max(1, min_area)


def resize_keep_aspect(image, width=None, height=None):
    if width is None and height is None:
        return image
    h, w = image.shape[:2]
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    return cv2.resize(image, dim, interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description='Pen tracking with HSV tuning')
    parser.add_argument('--video', '-v', type=str, default='pen_video.mp4', help='Path to video file (optional)')
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        # Fallback to webcam
        print(f"Warning: can't open {args.video} — falling back to webcam (0)")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: cannot open video or webcam.")
            sys.exit(1)

    controls_win = 'Controls'
    create_hsv_trackbars(controls_win)

    # Main loop
    while True:
        ret, frame = cap.read()
        if not ret:
            # Restart video if a file was used
            if args.video and args.video != '':
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                break

        frame = resize_keep_aspect(frame, width=800)

        lower, upper, min_area = get_trackbar_values(controls_win)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower, upper)

        # Clean mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)
        mask = cv2.GaussianBlur(mask, (7, 7), 0)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detected = False
        if contours:
            # pick the largest contour (likely the pen)
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(largest)
                cx = x + w // 2
                cy = y + h // 2
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1)
                cv2.putText(frame, f"Pen Detected (area={int(area)})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                detected = True

        if not detected:
            cv2.putText(frame, "No Pen Detected", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # Show results
        cv2.imshow('Pen Tracking', frame)
        cv2.imshow('Pen Mask', mask)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
