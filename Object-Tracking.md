import io
import cv2
import numpy as np
from dotenv import load_dotenv
from google.cloud import videointelligence_v1 as videointelligence


def detect_objects(path="./resource/cat.mp4", output_path="output_objects.mp4"):
    """Object tracking with bounding boxes, visualization and saving."""

    video_client = videointelligence.VideoIntelligenceServiceClient()
    features = [videointelligence.Feature.OBJECT_TRACKING]

    with io.open(path, "rb") as file:
        input_content = file.read()

    operation = video_client.annotate_video(
        request={"features": features, "input_content": input_content}
    )

    print("\nProcessing video for object tracking...")
    result = operation.result(timeout=500)
    print("Finished processing.\n")

    object_annotations = result.annotation_results[0].object_annotations

    # OpenCV video setup
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Writer for saving output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Build frame-wise object tracking data
    frame_annotations = {}

    for annotation in object_annotations:
        entity = annotation.entity.description
        for frame in annotation.frames:
            timestamp = frame.time_offset.total_seconds()
            frame_index = int(timestamp * fps)

            if frame_index >= total_frames:
                continue

            if frame_index not in frame_annotations:
                frame_annotations[frame_index] = []

            frame_annotations[frame_index].append({
                "entity": entity,
                "confidence": annotation.confidence,
                "box": frame.normalized_bounding_box
            })

    # Show live with annotation
    frame_id = 0
    cv2.namedWindow("Object Tracking", cv2.WINDOW_NORMAL)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        original_frame = frame.copy()

        if frame_id in frame_annotations:
            for obj in frame_annotations[frame_id]:
                box = obj["box"]
                entity = obj["entity"]
                confidence = obj["confidence"]

                x1 = int(box.left * width)
                y1 = int(box.top * height)
                x2 = int(box.right * width)
                y2 = int(box.bottom * height)

                label = f"{entity} ({confidence:.2f})"

                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

                # Also draw on saved frame
                cv2.rectangle(original_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(original_frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        # Resize window for display
        max_display_width = 800
        if frame.shape[1] > max_display_width:
            scale_ratio = max_display_width / frame.shape[1]
            frame = cv2.resize(frame, (0, 0), fx=scale_ratio, fy=scale_ratio)

        cv2.imshow("Object Tracking", frame)
        out_writer.write(original_frame)

        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord('q'):
            break

        frame_id += 1

    cap.release()
    out_writer.release()
    cv2.destroyAllWindows()
    print(f"Output video saved to: {output_path}")


if __name__ == '__main__':
    load_dotenv()
    detect_objects()
