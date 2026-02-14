#!/bin/bash
#
# Protocar RL Frontend - Development Environment Setup
# =====================================================
#
# This script sets up and runs the development environment for the
# Protocar RL Frontend dashboard application.
#
# Prerequisites:
#   - Python 3.x (with existing venv at python/venv)
#   - Node.js (v18+ recommended)
#   - npm or yarn
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Protocar RL Frontend - Setup${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Get the directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check if Python venv exists
if [ ! -d "python/venv" ]; then
    echo -e "${YELLOW}Warning: Python venv not found at python/venv${NC}"
    echo "Creating virtual environment..."
    python -m venv python/venv
fi

# Check for Node.js
if ! command -v node &> /dev/null; then
    echo -e "${RED}Error: Node.js is not installed${NC}"
    echo "Please install Node.js (v18+ recommended) from https://nodejs.org/"
    exit 1
fi

echo -e "${GREEN}Node.js version:${NC} $(node --version)"
echo -e "${GREEN}npm version:${NC} $(npm --version)"

# Install backend dependencies
echo ""
echo -e "${BLUE}Installing backend dependencies...${NC}"
if [ -f "backend/requirements.txt" ]; then
    source python/venv/Scripts/activate 2>/dev/null || source python/venv/bin/activate
    pip install -q -r backend/requirements.txt
    echo -e "${GREEN}Backend dependencies installed${NC}"
else
    echo -e "${YELLOW}Note: backend/requirements.txt not found, skipping...${NC}"
fi

# Install frontend dependencies
echo ""
echo -e "${BLUE}Installing frontend dependencies...${NC}"
if [ -d "frontend" ]; then
    cd frontend
    npm install
    cd ..
    echo -e "${GREEN}Frontend dependencies installed${NC}"
else
    echo -e "${YELLOW}Note: frontend directory not found, skipping...${NC}"
fi

echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Starting Development Servers${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Function to cleanup background processes on exit
cleanup() {
    echo ""
    echo -e "${YELLOW}Shutting down servers...${NC}"
    kill $(jobs -p) 2>/dev/null
    exit
}
trap cleanup SIGINT SIGTERM

# Start backend server
echo -e "${GREEN}Starting FastAPI backend server on port 8000...${NC}"
if [ -f "backend/main.py" ]; then
    # On Windows, use the C# DevServer for reliable hot reload
    if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" || "$OS" == "Windows_NT" ]]; then
        if [ -d "DevServer" ]; then
            echo -e "${GREEN}Using C# DevServer for hot reload...${NC}"
            cd DevServer
            dotnet build -c Release -v q 2>/dev/null || dotnet build -c Release
            dotnet run -c Release --no-build &
            BACKEND_PID=$!
            cd ..
        else
            echo -e "${YELLOW}DevServer not found, falling back to uvicorn...${NC}"
            source venv/Scripts/activate 2>/dev/null || source python/venv/bin/activate
            cd backend
            uvicorn main:app --host 0.0.0.0 --port 8000 &
            BACKEND_PID=$!
            cd ..
        fi
    else
        # On Unix, uvicorn --reload works fine
        source python/venv/bin/activate 2>/dev/null || source venv/bin/activate
        cd backend
        uvicorn main:app --reload --host 0.0.0.0 --port 8000 &
        BACKEND_PID=$!
        cd ..
    fi
    echo -e "${GREEN}Backend started (PID: $BACKEND_PID)${NC}"
else
    echo -e "${YELLOW}Warning: backend/main.py not found${NC}"
fi

# Start frontend server
echo -e "${GREEN}Starting React frontend on port 5173...${NC}"
if [ -d "frontend" ]; then
    cd frontend
    npm run dev &
    FRONTEND_PID=$!
    cd ..
    echo -e "${GREEN}Frontend started (PID: $FRONTEND_PID)${NC}"
else
    echo -e "${YELLOW}Warning: frontend directory not found${NC}"
fi

echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}Development servers are running!${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "Frontend:  ${BLUE}http://localhost:5173${NC}"
echo -e "Backend:   ${BLUE}http://localhost:8000${NC}"
echo -e "API Docs:  ${BLUE}http://localhost:8000/docs${NC}"
echo ""
echo -e "${YELLOW}Press Ctrl+C to stop all servers${NC}"
echo ""

# Wait for background processes
wait
