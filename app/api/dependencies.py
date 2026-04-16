"""
API Dependencies with Supabase JWT Support
"""
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.models.user import User
from app.services.auth_service import AuthService
from sqlalchemy import select


# Security scheme for Bearer token
security_optional = HTTPBearer(auto_error=False)


async def get_or_create_default_user_no_supabase(db: AsyncSession) -> User:
    """关闭 Supabase 认证时使用的占位用户（不存在则自动创建）。"""
    email = settings.DEFAULT_DEV_USER_EMAIL.strip()
    result = await db.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()
    if user:
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Inactive user",
            )
        return user
    user = User(
        email=email,
        full_name="Local Dev",
        is_active=True,
        is_verified=True,
        preferred_language="ja",
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security_optional),
    db: AsyncSession = Depends(get_db),
) -> User:
    """
    Get current authenticated user from Supabase JWT token
    
    Args:
        credentials: HTTP Authorization credentials with Bearer token
        db: Database session
        
    Returns:
        Authenticated User instance
        
    Raises:
        HTTPException: If authentication fails
    """
    if not settings.SUPABASE_AUTH_ENABLED:
        return await get_or_create_default_user_no_supabase(db)

    if not credentials or not getattr(credentials, "credentials", None):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials

    # Initialize auth service
    auth_service = AuthService(db)

    # Verify Supabase token
    token_payload = auth_service.verify_supabase_token(token)

    # Get or create user from token
    user = await auth_service.get_or_create_user_from_token(token_payload)

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inactive user"
        )

    return user


async def get_current_user_optional(
    credentials: HTTPAuthorizationCredentials | None = Depends(security_optional),
    db: AsyncSession = Depends(get_db),
) -> User | None:
    """
    Optional auth dependency.
    - Returns User when a valid Supabase JWT is provided
    - Returns None when no/invalid token is provided
    """
    if not settings.SUPABASE_AUTH_ENABLED:
        return await get_or_create_default_user_no_supabase(db)

    if not credentials or not getattr(credentials, "credentials", None):
        return None
    try:
        token = credentials.credentials
        auth_service = AuthService(db)
        token_payload = auth_service.verify_supabase_token(token)
        user = await auth_service.get_or_create_user_from_token(token_payload)
        if not user.is_active:
            return None
        return user
    except Exception:
        return None


async def get_current_active_user(
    current_user: User = Depends(get_current_user)
) -> User:
    """
    Get current active user
    
    Args:
        current_user: Current authenticated user
        
    Returns:
        Active User instance
        
    Raises:
        HTTPException: If user is not active
    """
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inactive user"
        )
    return current_user


async def get_current_verified_user(
    current_user: User = Depends(get_current_active_user)
) -> User:
    """
    Get current verified user
    
    Args:
        current_user: Current active user
        
    Returns:
        Verified User instance
        
    Raises:
        HTTPException: If user is not verified
    """
    if not current_user.is_verified:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User email not verified"
        )
    return current_user


# Optional: Legacy OAuth2 password flow support
from fastapi.security import OAuth2PasswordBearer

oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{settings.API_V1_STR}/auth/login", auto_error=False)


async def get_current_user_legacy(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
) -> User:
    """
    Get current user using legacy JWT (for backward compatibility)
    This should be deprecated in favor of Supabase authentication
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        user_id: str = payload.get("sub")
        if user_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    
    # Get user from database
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    
    if user is None:
        raise credentials_exception
    
    if not user.is_active:
        raise HTTPException(status_code=400, detail="Inactive user")
    
    return user
