import io
import cv2
import numpy as np
from dotenv import load_dotenv
from google.cloud import videointelligence_v1 as videointelligence


def detect_person(local_file_path="./resource/friends.mp4"):
    """Detects people in a video and displays annotations live in a OpenCV window."""

    # Init video intelligence client
    client = videointelligence.VideoIntelligenceServiceClient()

    # Read video bytes
    with io.open(local_file_path, "rb") as f:
        input_content = f.read()

    # Video context configuration
    config = videointelligence.PersonDetectionConfig(
        include_bounding_boxes=True,
        include_attributes=True,
        include_pose_landmarks=True,
    )
    context = videointelligence.VideoContext(person_detection_config=config)

    # Trigger video analysis
    operation = client.annotate_video(
        request={
            "features": [videointelligence.Feature.PERSON_DETECTION],
            "input_content": input_content,
            "video_context": context,
        }
    )

    print("Processing video for person detection...")
    result = operation.result(timeout=300)
    print("Finished processing.\n")

    annotation_result = result.annotation_results[0]

    # Load video for visualization
    cap = cv2.VideoCapture(local_file_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Frame mapping: map detection results to frames
    frame_annotations = {}

    for annotation in annotation_result.person_detection_annotations:
        for track in annotation.tracks:
            for obj in track.timestamped_objects:
                timestamp = obj.time_offset.total_seconds()
                frame_index = int(timestamp * fps)

                if frame_index >= total_frames:
                    continue

                if frame_index not in frame_annotations:
                    frame_annotations[frame_index] = []

                frame_annotations[frame_index].append(obj)

    frame_id = 0

    # Create window
    cv2.namedWindow("Live Person Detection", cv2.WINDOW_NORMAL)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id in frame_annotations:
            for obj in frame_annotations[frame_id]:
                # Draw bounding box
                box = obj.normalized_bounding_box
                x1 = int(box.left * width)
                y1 = int(box.top * height)
                x2 = int(box.right * width)
                y2 = int(box.bottom * height)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Draw attributes
                y_text = y1 - 10
                for attr in obj.attributes:
                    label = f"{attr.name}: {attr.value} ({attr.confidence:.2f})"
                    cv2.putText(frame, label, (x1, y_text),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                    y_text -= 15

                # Draw landmarks
                for landmark in obj.landmarks:
                    x = int(landmark.point.x * width)
                    y = int(landmark.point.y * height)
                    cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)

        # the frame for display
        max_display_width = 800
        if frame.shape[1] > max_display_width:
            scale_ratio = max_display_width / frame.shape[1]
            frame = cv2.resize(frame, (0, 0), fx=scale_ratio, fy=scale_ratio)

        # Display the frame (in BGR)
        cv2.imshow("Live Person Detection", frame)

        # Press 'q' to exit
        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord('q'):
            break

        frame_id += 1

    cap.release()
    cv2.destroyAllWindows()
    print("Live window closed.")


if __name__ == '__main__':
    load_dotenv()
    detect_person()
