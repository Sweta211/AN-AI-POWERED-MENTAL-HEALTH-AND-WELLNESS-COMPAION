import os
import cv2
import matplotlib.pyplot as plt


def extract_frames(input_path, output_folder):
    """Extract frames from a video and save them as PNG images."""

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    video = cv2.VideoCapture(input_path)

    count = 0
    success, image = video.read()

    while success:
        frame_path = os.path.join(output_folder, f"{count:04d}.png")
        cv2.imwrite(frame_path, image)

        success, image = video.read()
        count += 1

    video.release()
    print(f"Extracted {count} frames to folder: {output_folder}")


def detect_faces(image_path):
    """Detect faces in an image using Haar Cascade."""

    # Load the pre-trained Haar Cascade classifier
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not open image: {image_path}")
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Draw rectangles around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)

    return image


def process_video(input_path, frames_folder, output_folder):
    """Extract frames and detect faces in each frame."""

    extract_frames(input_path, frames_folder)

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    frame_files = sorted(
        [f for f in os.listdir(frames_folder) if f.endswith(".png")]
    )

    for frame_file in frame_files:
        frame_path = os.path.join(frames_folder, frame_file)

        processed_image = detect_faces(frame_path)

        if processed_image is not None:
            output_path = os.path.join(output_folder, frame_file)
            cv2.imwrite(output_path, processed_image)
            print(f"Processed frame saved: {output_path}")

    print(f"\nAll processed frames are saved in '{output_folder}'.")


def main():
    video_path = input("Enter the full path of the video: ")

    frames_folder = "extracted_frames"
    output_folder = "processed_frames"

    process_video(video_path, frames_folder, output_folder)


if __name__ == "__main__":
    main()