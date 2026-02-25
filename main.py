import argparse
from src.core import AIVisionCompanion

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Vision Companion V3 - Improved for Blind Assistance")
    parser.add_argument("--ip", type=str, default="172.16.126.56:8080", help="IP address of the phone camera")
    parser.add_argument("--source", type=str, choices=["ip", "webcam"], default="ip", help="Camera source")
    parser.add_argument("--model", type=str, default="yolov8m.pt", help="Path to YOLO model")
    parser.add_argument("--depth", action="store_true", help="Enable depth model (requires transformers + torch)")
    
    args = parser.parse_args()

    print("\n🚀 AI Vision Companion V3 - Improved for Blind Assistance")
    print("📦 Requirements: opencv-python ultralytics pyttsx3 SpeechRecognition pyaudio scipy")
    
    if args.depth:
        print("📦 Depth Model Enabled (requires transformers + torch)")
    
    print("\n")

    # CONFIGURATION
    if args.source == "webcam":
        stream_url = 0
        print("📷 Using Webcam")
    else:
        stream_url = f"http://{args.ip}/video"
        print(f"📡 Using IP Camera: {stream_url}")

    try:
        companion = AIVisionCompanion(use_depth_model=args.depth)
        # Allow overriding model if needed, though class currently hardcodes it. 
        # Ideally we'd pass model path to constructor, but for now we'll stick to the plan of just enabling CLI.
        # If we wanted to support model path, we'd need to update __init__ too.
        # Let's update __init__ to accept model path as well for completeness.
        if args.model != 'yolov8m.pt':
             print(f"⚠️  Note: Custom model path '{args.model}' passed but __init__ update needed to support it fully. Using default logic for now.")
        
        companion.run(stream_url)
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        import traceback

        traceback.print_exc()
