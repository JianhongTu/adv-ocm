#!/bin/bash

# Script to download OmniDocBench dataset from Hugging Face

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}OmniDocBench Dataset Downloader${NC}"
echo -e "${GREEN}======================================${NC}"

# Check if huggingface-cli is installed
if ! command -v huggingface-cli &> /dev/null; then
    echo -e "${RED}Error: huggingface-cli is not installed${NC}"
    echo -e "${YELLOW}Install it with: pip install huggingface-hub${NC}"
    exit 1
fi

# Set default download directory
DOWNLOAD_DIR="${1:-.}"

echo -e "${YELLOW}Downloading OmniDocBench dataset...${NC}"
echo -e "${YELLOW}Destination: ${DOWNLOAD_DIR}${NC}"
echo ""

# Create directory if it doesn't exist
mkdir -p "${DOWNLOAD_DIR}"

# Download the dataset
huggingface-cli download opendatalab/OmniDocBench \
  --repo-type dataset \
  --local-dir "${DOWNLOAD_DIR}" \
  --local-dir-use-symlinks False

echo ""
echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}✓ Dataset download completed!${NC}"
echo -e "${GREEN}======================================${NC}"
echo ""
echo -e "${YELLOW}Dataset location: ${DOWNLOAD_DIR}${NC}"
echo -e "${YELLOW}Next steps:${NC}"
echo "1. Update docker/deepseek/config.py with your INPUT_PATH and OUTPUT_PATH"
echo "2. Run: cd docker/deepseek && docker-compose up"
echo ""
