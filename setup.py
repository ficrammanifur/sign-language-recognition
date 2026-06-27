from setuptools import setup, find_packages

setup(
    name="sign-language-recognition",
    version="1.0.0",
    description="Real-time Sign Language Recognition using MediaPipe and LSTM",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "tensorflow>=2.13.0",
        "mediapipe>=0.10.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pandas>=2.0.0",
        "tqdm>=4.65.0",
        "flask>=2.3.0",
        "flask-cors>=4.0.0",
    ],
    entry_points={
        "console_scripts": [
            "sign-language=main:main",
        ],
    },
    python_requires=">=3.8",
)
