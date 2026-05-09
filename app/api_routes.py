from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from typing import Optional, List
from jose import jwt
from jose.exceptions import JWTError, ExpiredSignatureError
from passlib.context import CryptContext
from app.db import get_db
from app import crud, schemas
import os
from dotenv import load_dotenv
from pydantic import BaseModel
from fastapi.responses import JSONResponse

load_dotenv()

# Initialize router
auth_router = APIRouter(prefix="/auth", tags=["Authentication"])

# Security configuration
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Password hashing context (bcrypt_sha256 only) with tuned rounds for speed
pwd_context = CryptContext(
    schemes=["bcrypt_sha256"],
    deprecated="auto",
    bcrypt_sha256__default_rounds=12  # Balanced speed & security (~100ms per hash)
)
# Verify configured schemes in logs
try:
    print(f"[auth] CryptContext schemes: {pwd_context.schemes()}")
except Exception:
    pass


# ----------------------------
# Password utilities
# ----------------------------
def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against its hash."""
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """Hash a password."""
    hashed = pwd_context.hash(password)
    try:
        scheme_used = pwd_context.identify(hashed)
        print(f"[auth] Password hashed with scheme: {scheme_used}")
    except Exception:
        pass
    return hashed


# ----------------------------
# JWT token utilities
# ----------------------------
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    """Create a JWT access token."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def verify_token(token: str) -> Optional[dict]:
    """Verify and decode a JWT token."""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except ExpiredSignatureError:
        return None
    except JWTError:
        return None


# ----------------------------
# get_current_user dependency
# ----------------------------
def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
) -> schemas.UserInDB:
    """
    Get the current authenticated user from JWT token (Authorization header or 'session' cookie).
    """
    token_str: Optional[str] = None

    # 1) Try Authorization header: "Bearer <token>"
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        token_str = auth_header.split(" ", 1)[1].strip()

    # 2) Fallback: try 'session' cookie: "Bearer <token>"
    if not token_str:
        cookie_session = request.cookies.get("session")
        if cookie_session and cookie_session.lower().startswith("bearer "):
            token_str = cookie_session.split(" ", 1)[1].strip()

    # 3) If still no token → unauthorized
    if not token_str:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 4) Verify token
    payload = verify_token(token_str)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id_raw = payload.get("sub")
    if user_id_raw is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        user_id = int(user_id_raw)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 5) Fetch user from DB
    user = crud.get_user_by_id(db, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 6) Check if user is active
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inactive user",
        )

    return schemas.UserInDB(
        id=user.id,
        username=user.username,
        email=user.email,
        hashed_password=user.hashed_password,
        created_at=user.created_at,
        is_active=user.is_active,
    )


# ----------------------------
# Authentication endpoints
# ----------------------------
@auth_router.post("/register", response_model=schemas.UserRead, status_code=status.HTTP_201_CREATED)
async def register_user(
    user: schemas.UserCreate,
    db: Session = Depends(get_db),
):
    """
    Register a new user.
    """
    try:
        existing_user = crud.get_user_by_username(db, user.username)
        if existing_user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Username already registered",
            )

        existing_email = crud.get_user_by_email(db, user.email)
        if existing_email:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email already registered",
            )

        db_user = crud.create_user(db, user)
        if not db_user:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to create user",
            )

        return schemas.UserRead(
            id=db_user.id,
            username=db_user.username,
            email=db_user.email,
            created_at=db_user.created_at,
            is_active=db_user.is_active,
            transactions_count=0,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@auth_router.get("/me/mini", response_model=dict)
async def get_user_mini(
    current_user: schemas.UserInDB = Depends(get_current_user),
):
    """Lightweight version of /auth/me."""
    return {
        "id": current_user.id,
        "username": current_user.username,
        "email": current_user.email,
        "is_active": current_user.is_active,
    }


@auth_router.post("/login", response_model=dict)
async def login_user(
    user_credentials: schemas.UserLogin,
    db: Session = Depends(get_db),
):
    """
    Authenticate user and return JWT token + user info.
    """
    try:
        user = crud.authenticate_user(
            db,
            username=user_credentials.username,
            password=user_credentials.password,
        )

        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect username or password",
                headers={"WWW-Authenticate": "Bearer"},
            )

        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={"sub": str(user.id)},
            expires_delta=access_token_expires,
        )

        response = JSONResponse(
            content={
                "access_token": access_token,
                "token_type": "bearer",
                "user": {
                    "id": user.id,
                    "username": user.username,
                    "email": user.email,
                    "is_active": user.is_active,
                    "created_at": user.created_at.isoformat(),
                },
            }
        )

        # Set token in HTTP-only cookie (optional for you, header is still used)
        response.set_cookie(
            key="session",
            value=f"Bearer {access_token}",
            httponly=True,
            max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
            samesite="lax",
            secure=os.getenv("ENVIRONMENT") == "production",
        )

        return response

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@auth_router.post("/refresh", response_model=dict)
async def refresh_token(
    current_user: schemas.UserInDB = Depends(get_current_user),
):
    """
    Refresh the JWT access token.
    """
    try:
        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={"sub": str(current_user.id)},
            expires_delta=access_token_expires,
        )

        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        }

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@auth_router.get("/me")
async def get_current_user_me(
    current_user: schemas.UserInDB = Depends(get_current_user),
):
    """Return the currently authenticated user."""
    return current_user


@auth_router.post("/logout")
async def logout_user(
    current_user: schemas.UserInDB = Depends(get_current_user),
):
    """Client should discard token; this is just a semantic endpoint."""
    return {"message": "Successfully logged out"}


@auth_router.get("/health")
async def auth_health_check():
    """Health check for authentication service."""
    return {
        "status": "healthy",
        "service": "authentication",
        "timestamp": datetime.utcnow().isoformat(),
    }


# ----------------------------------------------------------------------------
# Transactions minimal router for E2E
# ----------------------------------------------------------------------------
transactions_router = APIRouter(tags=["Transactions"])


class TransactionCreateInput(BaseModel):
    user_id: Optional[int] = None
    amount: float
    category: str
    timestamp: Optional[datetime] = None


@transactions_router.post("/transactions", response_model=schemas.TransactionRead, status_code=status.HTTP_201_CREATED)
async def create_transaction_min(
    tx_in: TransactionCreateInput,
    db: Session = Depends(get_db),
    current_user: schemas.UserInDB = Depends(get_current_user),
):
    """Create a transaction bound to the authenticated user. Ignores mismatched user_id."""
    try:
        user_id = getattr(current_user, "id", None)
        if user_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized",
            )

        tx_create = schemas.TransactionCreate(
            amount=tx_in.amount,
            category=tx_in.category,
            timestamp=tx_in.timestamp if tx_in.timestamp is not None else None,
        )
        tx = crud.create_transaction(db, tx_create, user_id)
        if not tx:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to create transaction",
            )
        return tx
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@transactions_router.get("/transactions", response_model=List[schemas.TransactionRead])
async def list_transactions_min(
    db: Session = Depends(get_db),
    current_user: schemas.UserInDB = Depends(get_current_user),
):
    """List recent transactions for the authenticated user (limit 50)."""
    try:
        user_id = getattr(current_user, "id", None)
        if user_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized",
            )
        rows = crud.list_transactions(db, user_id=user_id, limit=50)
        return rows
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )