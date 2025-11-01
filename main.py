from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import chromadb
from sentence_transformers import SentenceTransformer
import httpx
import os
from typing import Optional, List, Dict
from dotenv import load_dotenv
import logging
import base64
from PIL import Image, ImageEnhance, ImageFilter
import io
import pytesseract
import re
from datetime import datetime

# Load environment variables from .env file
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Nepal Law Query API",
    description="Semantic search and AI-powered answers for Nepalese legal questions with OCR support",
    version="2.0.0"
)

# Add CORS middleware to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "*"  # Allow all origins for development
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models and database once on startup
logger.info("Loading embedding model and database...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path="./db_storage")

try:
    collection = client.get_collection(name="nepal_law")
    logger.info("✓ Models and database loaded successfully.")
except Exception as e:
    logger.error(f"⚠ ERROR: Could not load collection 'nepal_law': {e}")
    logger.error("Please ensure you have run the database setup script first!")
    collection = None

# Pydantic models for request validation
class QueryRequest(BaseModel):
    query: str

class OCRRequest(BaseModel):
    image: str  # Base64 encoded image

class Message(BaseModel):
    role: str
    content: str

class QueryResponse(BaseModel):
    answer: str
    context_used: Optional[List[str]] = None

class OCRResponse(BaseModel):
    text: str
    extracted_fields: Dict[str, str]
    language: Optional[str] = None
    confidence: Optional[float] = None

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "message": "Nepal Law Query API is running",
        "database_status": "connected" if collection else "not_connected",
        "endpoints": {
            "query": "/api/query",
            "chat": "/api/chat",
            "ocr": "/api/ocr",
            "ocr_upload": "/api/ocr/upload",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Detailed health check endpoint"""
    # Check if Tesseract is installed
    tesseract_available = False
    try:
        pytesseract.get_tesseract_version()
        tesseract_available = True
    except Exception:
        pass
    
    return {
        "status": "healthy",
        "database": "connected" if collection else "disconnected",
        "api_key_configured": bool(os.getenv("GEMINI_API_KEY")),
        "embedding_model": "all-MiniLM-L6-v2",
        "ocr_available": tesseract_available,
        "tesseract_version": str(pytesseract.get_tesseract_version()) if tesseract_available else "not_installed"
    }

def preprocess_image(image: Image.Image) -> Image.Image:
    """
    Preprocess image for better OCR accuracy
    """
    try:
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize if too large (max 3000px on longest side)
        max_size = 3000
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = tuple(int(dim * ratio) for dim in image.size)
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        
        # Convert to grayscale
        image = image.convert('L')
        
        # Increase contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(2.0)
        
        # Increase sharpness
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(2.0)
        
        # Apply slight blur to reduce noise
        image = image.filter(ImageFilter.MedianFilter(size=3))
        
        return image
    except Exception as e:
        logger.error(f"Image preprocessing error: {str(e)}")
        return image

def extract_citizenship_fields(text: str) -> Dict[str, str]:
    """
    Extract structured fields from Nepal Citizenship Certificate OCR text
    """
    fields = {}
    
    # Clean the text - remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[|]', 'I', text)  # Replace pipe with I
    
    logger.info(f"Processing OCR text (first 500 chars): {text[:500]}")
    
    # Citizenship Number patterns
    citizenship_patterns = [
        r'Citizenship\s+Certificate\s+No[.:]?\s*(\d{2}[-\s]?\d{2}[-\s]?\d{2}[-\s]?\d{5})',
        r'नागरिकता\s+प्रमाणपत्र\s+नं[.:]?\s*(\d{2}[-\s]?\d{2}[-\s]?\d{2}[-\s]?\d{5})',
        r'Certificate\s+No[.:]?\s*(\d{2}[-\s]?\d{2}[-\s]?\d{2}[-\s]?\d{5})',
        r'नागरिकता.*?(\d{2}[-\s]?\d{2}[-\s]?\d{2}[-\s]?\d{5})',
        r'(\d{2}[-\s]\d{2}[-\s]\d{2}[-\s]\d{5})',
    ]
    
    for pattern in citizenship_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
        if match:
            # Clean the citizenship number
            citizenship_no = match.group(1).replace(' ', '-')
            if re.match(r'\d{2}-\d{2}-\d{2}-\d{5}', citizenship_no):
                fields['citizenship'] = citizenship_no
                logger.info(f"Found citizenship: {citizenship_no}")
                break
    
    # Full Name patterns
    name_patterns = [
        r'Full\s+Name[.:]?\s*([A-Z][A-Za-z\s]{2,40}?)(?=\s*(?:Date|Year|Sex|District|$))',
        r'Name[.:]?\s*([A-Z][A-Za-z\s]{2,40}?)(?=\s*(?:Date|Year|Sex|District|$))',
        r'नाम[.:]?\s*([A-Z][A-Za-z\s]{2,40}?)(?=\s*(?:Year|Date|Sex|$))',
    ]
    
    for pattern in name_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            name = match.group(1).strip()
            # Validate name (2-4 words, only letters and spaces)
            words = name.split()
            if 1 <= len(words) <= 4 and all(w.isalpha() for w in words):
                fields['fullName'] = name
                logger.info(f"Found name: {name}")
                break
    
    # Date of Birth patterns
    dob_patterns = [
        r'Date\s+of\s+Birth[^:]*:\s*Year[:\s]*(\d{4})\s*Month[:\s]*([A-Z]{3})\s*Day[:\s]*(\d{1,2})',
        r'Year[:\s]*(\d{4})\s*Month[:\s]*([A-Z]{3})\s*Day[:\s]*(\d{1,2})',
        r'जन्म.*?Year[:\s]*(\d{4})\s*Month[:\s]*([A-Z]{3})\s*Day[:\s]*(\d{1,2})',
    ]
    
    month_map = {
        'JAN': '01', 'FEB': '02', 'MAR': '03', 'APR': '04',
        'MAY': '05', 'JUN': '06', 'JUL': '07', 'AUG': '08',
        'SEP': '09', 'OCT': '10', 'NOV': '11', 'DEC': '12',
        'BAIS': '01', 'JETH': '02', 'ASAR': '03', 'SAWAN': '04',
        'BHADR': '05', 'ASOJ': '06', 'KART': '07', 'MANG': '08',
        'POUSH': '09', 'MAGH': '10', 'FALG': '11', 'CHAIT': '12'
    }
    
    for pattern in dob_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            year = match.group(1)
            month = match.group(2).upper()[:4]  # Take first 4 chars
            day = match.group(3).zfill(2)
            
            # Convert month to number
            month_num = None
            for key in month_map:
                if month.startswith(key[:3]):
                    month_num = month_map[key]
                    break
            
            if month_num:
                # Convert BS to AD (approximate)
                year_ad = int(year) - 57 if int(year) > 2000 else int(year)
                fields['dateOfBirth'] = f"{year_ad}-{month_num}-{day}"
                logger.info(f"Found DOB: {fields['dateOfBirth']}")
                break
    
    # Sex/Gender
    sex_patterns = [
        r'Sex[.:]?\s*(Male|Female|M|F)',
        r'Gender[.:]?\s*(Male|Female|M|F)',
        r'लिंग[.:]?\s*(पुरुष|महिला|Male|Female)',
    ]
    
    for pattern in sex_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
        if match:
            sex = match.group(1).upper()
            if sex in ['MALE', 'M', 'पुरुष']:
                fields['sex'] = 'Male'
            elif sex in ['FEMALE', 'F', 'महिला']:
                fields['sex'] = 'Female'
            logger.info(f"Found sex: {fields.get('sex')}")
            break
    
    # District patterns
    district_patterns = [
        r'District[.:]?\s*([A-Za-z\s]{3,30}?)(?=\s*Municipality|Ward|$)',
        r'जिल्ला[.:]?\s*([A-Za-z\s]{3,30}?)(?=\s*Municipality|Ward|नगर|$)',
    ]
    
    for pattern in district_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
        if match:
            district = match.group(1).strip()
            if len(district) >= 3 and not re.search(r'\d', district):
                fields['district'] = district
                logger.info(f"Found district: {district}")
                break
    
    # Municipality patterns
    municipality_patterns = [
        r'Municipality[.:]?\s*([A-Za-z\s]{3,40}?)(?=\s*Ward|District|$)',
        r'नगरपालिका[.:]?\s*([A-Za-z\s]{3,40}?)(?=\s*Ward|$)',
    ]
    
    for pattern in municipality_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
        if match:
            municipality = match.group(1).strip()
            if len(municipality) >= 3 and not re.search(r'\d', municipality):
                fields['municipality'] = municipality
                logger.info(f"Found municipality: {municipality}")
                break
    
    # Ward Number patterns
    ward_patterns = [
        r'Ward\s+No[.:]?\s*(\d{1,2})',
        r'वडा\s+नं[.:]?\s*(\d{1,2})',
        r'Ward[.:]?\s*(\d{1,2})',
    ]
    
    for pattern in ward_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
        if match:
            ward = match.group(1)
            fields['ward'] = ward
            logger.info(f"Found ward: {ward}")
            break
    
    # Birth Place patterns
    birth_place_patterns = [
        r'Birth\s+Place[.:]?\s*District[.:]?\s*([A-Za-z\s]{3,30}?)(?=\s*Municipality|$)',
        r'जन्म\s+स्थान.*?District[.:]?\s*([A-Za-z\s]{3,30}?)(?=\s*Municipality|$)',
    ]
    
    for pattern in birth_place_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
        if match:
            birth_place = match.group(1).strip()
            if len(birth_place) >= 3:
                fields['birthPlace'] = birth_place
                logger.info(f"Found birth place: {birth_place}")
                break
    
    # Province patterns
    province_patterns = [
        r'Province[.:]?\s*(\d|[A-Za-z\s]{3,30}?)(?=\s*District|$)',
        r'प्रदेश[.:]?\s*(\d|[A-Za-z\s]{3,30}?)(?=\s*District|$)',
    ]
    
    for pattern in province_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
        if match:
            province = match.group(1).strip()
            fields['province'] = province
            logger.info(f"Found province: {province}")
            break
    
    # Try to extract father/mother names if present
    father_patterns = [
        r"(?:Father|बाबु)['']?s?\s*Name[.:]?\s*([A-Z][A-Za-z\s]{2,40}?)(?=\s*Mother|District|$)",
    ]
    
    for pattern in father_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
        if match:
            father_name = match.group(1).strip()
            words = father_name.split()
            if 1 <= len(words) <= 4 and all(w.isalpha() for w in words):
                fields['fatherName'] = father_name
                logger.info(f"Found father name: {father_name}")
                break
    
    mother_patterns = [
        r"(?:Mother|आमा)['']?s?\s*Name[.:]?\s*([A-Z][A-Za-z\s]{2,40}?)(?=\s*Father|District|$)",
    ]
    
    for pattern in mother_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
        if match:
            mother_name = match.group(1).strip()
            words = mother_name.split()
            if 1 <= len(words) <= 4 and all(w.isalpha() for w in words):
                fields['motherName'] = mother_name
                logger.info(f"Found mother name: {mother_name}")
                break
    
    logger.info(f"Extracted fields: {fields}")
    return fields

def extract_text_from_image(image_data: bytes, languages: List[str] = ['eng', 'nep']) -> dict:
    """
    Extract text from image using Tesseract OCR with preprocessing
    
    Args:
        image_data: Image bytes
        languages: List of language codes to detect
    
    Returns:
        Dictionary with extracted text, fields, and metadata
    """
    try:
        # Open and preprocess image
        image = Image.open(io.BytesIO(image_data))
        
        # Preprocess for better OCR
        processed_image = preprocess_image(image)
        
        # Configure Tesseract for multiple languages
        lang_string = '+'.join(languages)
        
        # Extract text with multiple PSM modes for better accuracy
        custom_configs = [
            r'--oem 3 --psm 6',  # Uniform block of text
            r'--oem 3 --psm 3',  # Fully automatic
            r'--oem 3 --psm 11', # Sparse text
        ]
        
        best_text = ""
        best_confidence = 0
        
        for config in custom_configs:
            try:
                text = pytesseract.image_to_string(
                    processed_image, 
                    lang=lang_string, 
                    config=config
                )
                
                # Get confidence scores
                data = pytesseract.image_to_data(
                    processed_image, 
                    lang=lang_string, 
                    config=config,
                    output_type=pytesseract.Output.DICT
                )
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                
                if avg_confidence > best_confidence:
                    best_confidence = avg_confidence
                    best_text = text
            except Exception as e:
                logger.warning(f"OCR attempt with config {config} failed: {str(e)}")
                continue
        
        # Extract structured fields from the text
        extracted_fields = extract_citizenship_fields(best_text)
        
        return {
            "text": best_text.strip(),
            "extracted_fields": extracted_fields,
            "confidence": best_confidence,
            "languages": languages,
            "success": True
        }
    except Exception as e:
        logger.error(f"OCR extraction error: {str(e)}")
        return {
            "text": "",
            "extracted_fields": {},
            "confidence": 0,
            "languages": languages,
            "success": False,
            "error": str(e)
        }

@app.post("/api/ocr")
async def handle_ocr_base64(ocr_data: OCRRequest):
    """
    Handle OCR from base64 encoded image
    
    Args:
        ocr_data: OCRRequest containing base64 encoded image
    
    Returns:
        OCRResponse with extracted text and structured fields
    """
    try:
        # Decode base64 image
        image_base64 = ocr_data.image
        if ',' in image_base64:
            image_base64 = image_base64.split(',')[1]
        
        image_data = base64.b64decode(image_base64)
        
        # Extract text and fields
        result = extract_text_from_image(image_data)
        
        if not result["success"]:
            raise HTTPException(
                status_code=500,
                detail=f"OCR extraction failed: {result.get('error', 'Unknown error')}"
            )
        
        if not result["text"]:
            return OCRResponse(
                text="",
                extracted_fields={},
                language=None,
                confidence=0.0
            )
        
        logger.info(f"OCR extracted {len(result['text'])} characters with {result['confidence']:.2f}% confidence")
        logger.info(f"Extracted {len(result['extracted_fields'])} fields")
        
        return OCRResponse(
            text=result["text"],
            extracted_fields=result["extracted_fields"],
            language='+'.join(result["languages"]),
            confidence=result["confidence"]
        )
        
    except base64.binascii.Error as e:
        logger.error(f"Base64 decode error: {str(e)}")
        raise HTTPException(
            status_code=400,
            detail="Invalid base64 image data"
        )
    except Exception as e:
        logger.error(f"OCR error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"OCR processing error: {str(e)}"
        )

@app.post("/api/ocr/upload")
async def handle_ocr_upload(file: UploadFile = File(...)):
    """
    Handle OCR from uploaded file
    
    Args:
        file: Uploaded image file
    
    Returns:
        OCRResponse with extracted text and structured fields
    """
    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=400,
                detail="File must be an image (JPEG, PNG, etc.)"
            )
        
        # Read file data
        image_data = await file.read()
        
        # Extract text and fields
        result = extract_text_from_image(image_data)
        
        if not result["success"]:
            raise HTTPException(
                status_code=500,
                detail=f"OCR extraction failed: {result.get('error', 'Unknown error')}"
            )
        
        if not result["text"]:
            return OCRResponse(
                text="No text detected in the image.",
                extracted_fields={},
                language=None,
                confidence=0.0
            )
        
        logger.info(f"OCR extracted {len(result['text'])} characters with {result['confidence']:.2f}% confidence")
        logger.info(f"Extracted {len(result['extracted_fields'])} fields: {list(result['extracted_fields'].keys())}")
        
        return OCRResponse(
            text=result["text"],
            extracted_fields=result["extracted_fields"],
            language='+'.join(result["languages"]),
            confidence=result["confidence"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"OCR upload error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"OCR processing error: {str(e)}"
        )

@app.post("/api/chat/ocr")
async def handle_chat_with_ocr(query_data: QueryRequest):
    """
    Handle chat with OCR extracted text as context
    """
    if not collection:
        raise HTTPException(
            status_code=500, 
            detail="Database collection not initialized."
        )
    
    extracted_text = query_data.query.strip()
    
    if not extracted_text:
        raise HTTPException(status_code=400, detail="No text provided")
    
    logger.info(f"Processing OCR text query: {extracted_text[:100]}...")
    
    try:
        query_embedding = embedding_model.encode(extracted_text).tolist()
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5
        )
        
        context_chunks = results['documents'][0] if results['documents'] else []
        context_str = "\n\n---\n\n".join(context_chunks) if context_chunks else ""
        
        system_instruction = (
            "You are a helpful AI assistant for Nepalese legal documents. "
            "The user has uploaded an image of a citizenship certificate, and OCR has extracted the text. "
            "Your job is to:\n"
            "1. Analyze the extracted text and confirm it's a citizenship certificate\n"
            "2. Explain the key information in simple terms\n"
            "3. Use the legal context to provide relevant guidance\n"
            "4. If it's incomplete, mention what information is visible\n\n"
            "Be clear, concise, and helpful."
        )
        
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY not configured"
            )
        
        api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash-exp:generateContent?key={api_key}"
        
        prompt = f"Extracted Text from Citizenship Certificate:\n{extracted_text}"
        if context_str:
            prompt += f"\n\nRelevant Legal Context:\n{context_str}"
        
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "systemInstruction": {
                "parts": [{"text": system_instruction}]
            },
            "generationConfig": {
                "temperature": 0.4,
                "maxOutputTokens": 800
            }
        }
        
        async with httpx.AsyncClient(timeout=30.0) as http_client:
            response = await http_client.post(api_url, json=payload)
            response.raise_for_status()
            result_json = response.json()
            
            candidates = result_json.get('candidates', [])
            if not candidates:
                raise HTTPException(
                    status_code=500,
                    detail="No response generated"
                )
            
            answer = (
                candidates[0]
                .get('content', {})
                .get('parts', [{}])[0]
                .get('text', 'Could not analyze the document.')
            )
            
            logger.info("Successfully analyzed OCR document")
            
            return QueryResponse(
                answer=answer,
                context_used=context_chunks[:3]
            )
            
    except Exception as e:
        logger.error(f"Error processing OCR chat: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}"
        )

@app.post("/api/chat")
async def handle_chat(query_data: QueryRequest):
    """Handle chat messages with conversational context"""
    if not collection:
        raise HTTPException(
            status_code=500, 
            detail="Database collection not initialized."
        )
    
    user_query = query_data.query.strip()
    
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    logger.info(f"Processing chat query: {user_query[:100]}...")
    
    try:
        query_embedding = embedding_model.encode(user_query).tolist()
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5
        )
        
        context_chunks = results['documents'][0] if results['documents'] else []
        
        if not context_chunks:
            return QueryResponse(
                answer="I couldn't find relevant legal information. However, I can help with government procedures like voter ID, passports, citizenship certificates, and more. Please ask about these topics!",
                context_used=[]
            )
        
        context_str = "\n\n---\n\n".join(context_chunks)
        
        system_instruction = (
            "You are a helpful AI assistant for Nepalese citizens helping them understand "
            "government procedures and legal requirements. Answer questions in a friendly, "
            "conversational, and easy-to-understand manner.\n\n"
            "Guidelines:\n"
            "- Use the provided legal context to answer accurately\n"
            "- Break down complex procedures into clear steps\n"
            "- Be friendly and use 'Namaste' when appropriate\n"
            "- Keep answers concise but complete (3-5 sentences)\n"
            "- If unsure, acknowledge it honestly"
        )
        
        api_key = os.getenv("GEMINI_API_KEY", "")
        
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY not configured"
            )
        
        api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash-exp:generateContent?key={api_key}"
        
        payload = {
            "contents": [{
                "parts": [{"text": f"User's Question: {user_query}"}]
            }],
            "systemInstruction": {
                "parts": [{
                    "text": f"{system_instruction}\n\n**Provided Legal Context:**\n{context_str}"
                }]
            },
            "generationConfig": {
                "temperature": 0.4,
                "maxOutputTokens": 800
            }
        }
        
        async with httpx.AsyncClient(timeout=30.0) as http_client:
            response = await http_client.post(api_url, json=payload)
            response.raise_for_status()
            result_json = response.json()
            
            candidates = result_json.get('candidates', [])
            if not candidates:
                raise HTTPException(
                    status_code=500,
                    detail="No response generated"
                )
            
            answer = (
                candidates[0]
                .get('content', {})
                .get('parts', [{}])[0]
                .get('text', 'No answer could be generated.')
            )
            
            logger.info("Successfully generated answer")
            
            return QueryResponse(
                answer=answer,
                context_used=context_chunks[:3]
            )
            
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error: {str(e)}"
        )

@app.post("/api/query", response_model=QueryResponse)
async def handle_query(query_data: QueryRequest):
    """Legacy endpoint - redirects to chat"""
    return await handle_chat(query_data)

if __name__ == "__main__":
    logger.info("Starting Nepal Law Query API server with enhanced OCR support...")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )