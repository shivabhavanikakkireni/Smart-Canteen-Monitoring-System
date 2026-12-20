# Smart Canteen Monitoring System

A Computer Vision dashboard that detects people, tracks them with unique IDs, identifies queue formations, calculates dwell times, and exports analytics.

## Features
- **Person Detection:** MediaPipe Object Detector (`EfficientDet-Lite0`)
- **Tracking + Re-ID:** Custom `CentroidTracker` with Position + Time + Color (HSV histogram) memory
- **Queue Detection:** Dynamic Auto-Detection (proximity clustering) or Fixed Polygon zone
- **Filters:** Speed (excludes passersby), Height (ignores small objects), and Aspect Ratio (filters seated people)
- **Analytics Dashboard:** Built with Streamlit — live preview, KPI metrics, 10-second peak windows, dwell-time charts, and CSV exports
- **Input Sources:** Uploaded MP4, default video, Laptop Webcam, and Live Android IP Webcam

## How to Run
1. Activate your virtual environment:
   ```powershell
   .venv\Scripts\Activate

2.Install dependencies:
pip install -r requirements

3. Run the application:.txt

streamlit run app.py

### 4. Quick Demo Prep Tips
- **Test once before presenting:** Open `app.py` with `food_1.mp4` and confirm your preferred slider settings (`score_threshold`, `min_box_height`, `min_aspect_ratio`, `max_neighbor_dist`, `max_queue_speed`).
- **Keep a backup video:** If Wi-Fi is slow during a live IP Webcam demo, switch right back to **Default Video (`food_1.mp4`)** or **Upload Video** so your demo still runs smoothly.
- **Have your CSV ready:** Download one sample `queue_dwell_report.csv` and `queue_timeline_report.csv` ahead of time in case you want to open them in Excel.

Let me know if you want to generate a quick architecture diagram or presentation slide outline for explaining the project!
