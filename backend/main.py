"""
QueryMax - Main FastAPI Application
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.query_endpoint import router as query_router
from config import API_HOST, API_PORT

# Create FastAPI app
app = FastAPI(
    title="QueryMax",
    description="Database middleware for AI agents with 6-layer security",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(query_router, prefix="/api/v1", tags=["Query"])

# Root endpoint
@app.get("/")
async def root():
    return {
        "service": "QueryMax",
        "version": "1.0.0",
        "description": "Database middleware for AI agents",
        "docs": "/docs"
    }

# Startup event
@app.on_event("startup")
async def startup_event():
    logger.info("QueryMax starting up...")
    logger.info("All security layers initialized")

# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    logger.info("QueryMax shutting down...")

if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"Starting QueryMax on {API_HOST}:{API_PORT}")
    
    uvicorn.run(
        "main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True  # Dev mode
    )