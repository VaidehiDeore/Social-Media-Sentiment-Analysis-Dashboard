from src.utils import create_required_folders
from src.generate_dataset import generate_dataset
from src.model_training import train_model

def main():
    print("Starting Social Media Sentiment Analysis Pipeline...\n")

    create_required_folders()

    print("\nStep 1: Generating synthetic dataset...")
    generate_dataset(rows=1200)

    print("\nStep 2: Training sentiment analysis model...")
    train_model()

    print("\nPipeline completed successfully!")
    print("Now run the dashboard using:")
    print("streamlit run app/app.py")

if __name__ == "__main__":
    main()