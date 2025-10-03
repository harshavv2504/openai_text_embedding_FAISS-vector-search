"""
Setup Script for OpenAI FAISS Project
Helps with initial setup and environment configuration.
"""

import os
import sys

def check_requirements():
    """Check if required packages are installed."""
    required_packages = [
        'openai',
        'faiss-cpu',
        'numpy',
        'pandas',
        'python-dotenv',
        'tqdm'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"  - {package}")
        print("\nInstall them with:")
        print("pip install -r requirements.txt")
        return False
    else:
        print("✅ All required packages are installed")
        return True

def check_api_key():
    """Check if OpenAI API key is configured."""
    api_key = os.getenv('OPENAI_API_KEY')
    
    if not api_key:
        print("❌ OpenAI API key not found")
        print("\nTo set up your API key:")
        print("1. Get your API key from: https://platform.openai.com/account/api-keys")
        print("2. Copy env_template.txt to .env")
        print("3. Add your API key to the .env file")
        print("4. Set the environment variable:")
        print("   export OPENAI_API_KEY='your-api-key-here'")
        return False
    else:
        print("✅ OpenAI API key is configured")
        return True

def check_data_files():
    """Check if data files exist."""
    data_files = [
        'data/IndiVillage_Tech_Solutions_Overview.txt',
        'data/faq.txt'
    ]
    
    missing_files = []
    
    for file_path in data_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print("❌ Missing data files:")
        for file_path in missing_files:
            print(f"  - {file_path}")
        print("\nMake sure the data files are in the data/ directory")
        return False
    else:
        print("✅ All data files are present")
        return True

def create_env_file():
    """Create .env file from template if it doesn't exist."""
    if not os.path.exists('.env'):
        if os.path.exists('env_template.txt'):
            print("📝 Creating .env file from template...")
            with open('env_template.txt', 'r') as template:
                content = template.read()
            
            with open('.env', 'w') as env_file:
                env_file.write(content)
            
            print("✅ Created .env file")
            print("⚠️  Please edit .env and add your OpenAI API key")
            return False
        else:
            print("❌ env_template.txt not found")
            return False
    else:
        print("✅ .env file already exists")
        return True

def main():
    """Main setup function."""
    print("🚀 OpenAI FAISS Project Setup")
    print("=" * 40)
    
    all_good = True
    
    # Check requirements
    print("\n1. Checking requirements...")
    if not check_requirements():
        all_good = False
    
    # Check data files
    print("\n2. Checking data files...")
    if not check_data_files():
        all_good = False
    
    # Check/create .env file
    print("\n3. Checking environment configuration...")
    if not create_env_file():
        all_good = False
    
    # Check API key
    print("\n4. Checking API key...")
    if not check_api_key():
        all_good = False
    
    # Summary
    print("\n" + "=" * 40)
    if all_good:
        print("✅ Setup complete! You can now:")
        print("  1. Run: python build_index.py")
        print("  2. Run: python chatbot.py")
        print("  3. Run: python compare_systems.py")
    else:
        print("❌ Setup incomplete. Please fix the issues above.")
        print("\nNext steps:")
        print("  1. Install missing packages: pip install -r requirements.txt")
        print("  2. Add your OpenAI API key to .env file")
        print("  3. Ensure data files are present")
        print("  4. Run this setup script again")

if __name__ == "__main__":
    main()
