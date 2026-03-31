# SciClaim_Retrieval

## 1. Install Java (required for Pyserini/Lucene)
### Mac:
brew install openjdk@21
#### Ubuntu/Colab:
sudo apt-get install openjdk-21-jdk
#### Windows: download from https://adoptium.net

## 2. Create and activate venv
- python -m venv venv
- Then
   -For Mac/Linux: source venv/bin/activate
   -For Windows: venv\Scripts\activate

## 3. Install everything
pip install -r requirements.txt

## 4. Run
python pipeline.py

## 5. After things are submitted and you want to uninstall Java 21, do this:
### Mac
brew uninstall openjdk@21
#### Ubuntu/Colab
sudo apt-get remove -y openjdk-21-jdk
sudo apt-get autoremove -y   # cleans up leftover dependencies
#### Windows
Control Panel → Programs → Uninstall a Program → find Java 21 → Uninstall



# Notes:
- When we submit, we will need to delete the all the stuff in data
    - build installing scifact into the code if not already installed. and test before submission
    