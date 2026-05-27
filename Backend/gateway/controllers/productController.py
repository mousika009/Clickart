import json
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from sqlalchemy import func
from sqlalchemy.sql import text

from models.database import get_db, generate_embedding
from models.models import Category, Product, Pricing, Inventory, ProductDescription, ProductEmbedding, UserSearchLog
from models.schemas import (
    CategoryResponse, CategoryCreate, ProductResponse, ProductCreate, ProductUpdate,
    SemanticSearchRequest, SemanticSearchResponse, SearchLogResponse
)

# Router instantiation
router = APIRouter(prefix="/products", tags=["Product Catalog"])

# Helper function to assemble unified product details
def assemble_product_details(p: Product, db: Session) -> ProductResponse:
    # 1. Base details
    category_name = p.category.name if p.category else "Uncategorized"
    
    # 2. Price and discount percentage
    price_info = p.pricing
    original_price = price_info.price if price_info else 0.0
    discount_pct = price_info.discount_percentage if price_info else 0.0
    final_price = round(original_price * (1 - discount_pct / 100.0), 2)
    
    # 3. Stock and Warehouse
    inv_info = p.inventory
    stock = inv_info.stock_quantity if inv_info else 0
    wh = inv_info.warehouse_location if inv_info else "WH-General"
    restock_date = inv_info.restock_date if inv_info else None
    
    # 4. Descriptions, Key Features, and Tech Specs
    desc_info = p.description
    long_desc = desc_info.long_description if desc_info else "No description provided."
    
    key_features = []
    if desc_info and desc_info.key_features:
        try:
            key_features = json.loads(desc_info.key_features)
        except Exception:
            key_features = [desc_info.key_features]
            
    tech_specs = {}
    if desc_info and desc_info.technical_specs:
        try:
            tech_specs = json.loads(desc_info.technical_specs)
        except Exception:
            pass
            
    # 5. Search tags
    tags = []
    emb_info = p.embedding
    if emb_info and emb_info.tags:
        try:
            tags = json.loads(emb_info.tags)
        except Exception:
            tags = emb_info.tags.split(",")
            
    return ProductResponse(
        id=p.id,
        name=p.name,
        brand=p.brand,
        categoryId=p.category_id,
        categoryName=category_name,
        imageColor=p.image_color,
        image=p.image,
        rating=p.rating,
        price=final_price,
        originalPrice=original_price,
        discountPercentage=discount_pct,
        stock=stock,
        warehouse=wh,
        restockDate=restock_date,
        longDescription=long_desc,
        keyFeatures=key_features,
        technicalSpecs=tech_specs,
        tags=tags
    )

# --- CATEGORIES ENDPOINTS ---

@router.get("/categories", response_model=List[CategoryResponse])
def get_categories(db: Session = Depends(get_db)):
    return db.query(Category).all()

@router.post("/categories", response_model=CategoryResponse, status_code=status.HTTP_201_CREATED)
def create_category(cat: CategoryCreate, db: Session = Depends(get_db)):
    cat_id = "cat-" + cat.name.lower().replace(" ", "-").replace("&", "and")
    # Avoid duplicates
    existing = db.query(Category).filter(Category.id == cat_id).first()
    if existing:
        return existing
        
    new_cat = Category(id=cat_id, name=cat.name, icon=cat.icon)
    db.add(new_cat)
    db.commit()
    db.refresh(new_cat)
    return new_cat

# --- PRODUCTS LISTING & FILTERING ---

@router.get("", response_model=List[ProductResponse])
def get_products(
    categoryId: Optional[str] = None,
    maxPrice: Optional[float] = None,
    inStockOnly: Optional[bool] = False,
    brands: Optional[str] = None,
    sortBy: Optional[str] = "relevance",
    db: Session = Depends(get_db)
):
    query = db.query(Product)
    
    # 1. Category Filter
    if categoryId and categoryId != "all":
        query = query.filter(Product.category_id == categoryId)
        
    # 2. Brand Filter
    if brands:
        brand_list = [b.strip().lower() for b in brands.split(",") if b.strip()]
        if brand_list:
            query = query.filter(func.lower(Product.brand).in_(brand_list))
            
    # Load all products and perform downstream computed property filters
    all_products = query.all()
    results = []
    
    for p in all_products:
        prod_details = assemble_product_details(p, db)
        
        # 3. Max Price Filter (Filtering on computed discounted price)
        if maxPrice is not None and prod_details.price > maxPrice:
            continue
            
        # 4. Stock Filter
        if inStockOnly and prod_details.stock <= 0:
            continue
            
        results.append(prod_details)
        
    # 5. Sorting
    if sortBy == "price-asc":
        results.sort(key=lambda x: x.price)
    elif sortBy == "price-desc":
        results.sort(key=lambda x: x.price, reverse=True)
    elif sortBy == "rating":
        results.sort(key=lambda x: x.rating, reverse=True)
    elif sortBy == "popular":
        results.sort(key=lambda x: x.name)
        
    return results

# --- VIEW DETAILED PRODUCT INFORMATION ---

@router.get("/{id}", response_model=ProductResponse)
def get_product_by_id(id: str, db: Session = Depends(get_db)):
    p = db.query(Product).filter(Product.id == id).first()
    if not p:
        raise HTTPException(status_code=404, detail=f"Product with ID {id} not found.")
    return assemble_product_details(p, db)

# --- PRODUCT CRUD OPERATIONS ---

@router.post("", response_model=ProductResponse, status_code=status.HTTP_201_CREATED)
def create_product(p_data: ProductCreate, db: Session = Depends(get_db)):
    # Create unique string ID
    prod_id = "prod-" + p_data.name.lower().replace(" ", "-").replace("&", "and")
    
    # Check if duplicate ID exists
    existing = db.query(Product).filter(Product.id == prod_id).first()
    if existing:
        raise HTTPException(status_code=400, detail=f"Product with name '{p_data.name}' already exists.")
        
    # Verify Category exists
    cat = db.query(Category).filter(Category.id == p_data.categoryId).first()
    if not cat:
        raise HTTPException(status_code=400, detail=f"Category with ID {p_data.categoryId} does not exist.")
        
    try:
        # 1. Base Product
        new_prod = Product(
            id=prod_id,
            name=p_data.name,
            brand=p_data.brand,
            category_id=p_data.categoryId,
            image_color=p_data.imageColor,
            image=p_data.image,
            rating=p_data.rating
        )
        db.add(new_prod)
        
        # 2. Pricing
        pricing = Pricing(
            product_id=prod_id,
            price=p_data.price,
            discount_percentage=p_data.discountPercentage
        )
        db.add(pricing)
        
        # 3. Inventory
        inventory = Inventory(
            product_id=prod_id,
            stock_quantity=p_data.stockQuantity,
            warehouse_location=p_data.warehouseLocation,
            restock_date=datetime.utcnow().isoformat().split('T')[0]
        )
        db.add(inventory)
        
        # 4. Description
        desc = ProductDescription(
            product_id=prod_id,
            long_description=p_data.longDescription,
            key_features=json.dumps(p_data.keyFeatures),
            technical_specs=json.dumps(p_data.technicalSpecs)
        )
        db.add(desc)
        
        # 5. Semantic Embedding Vector Generation
        embedding_text = f"{p_data.name} {p_data.brand} {p_data.longDescription} {' '.join(p_data.tags)}"
        vector = generate_embedding(embedding_text)
        
        emb = ProductEmbedding(
            product_id=prod_id,
            tags=json.dumps(p_data.tags),
            embedding=json.dumps(vector)
        )
        db.add(emb)
        
        db.commit()
        db.refresh(new_prod)
        
        return assemble_product_details(new_prod, db)
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error inserting product: {str(e)}")

@router.put("/{id}", response_model=ProductResponse)
def update_product(id: str, p_data: ProductUpdate, db: Session = Depends(get_db)):
    p = db.query(Product).filter(Product.id == id).first()
    if not p:
        raise HTTPException(status_code=404, detail=f"Product with ID {id} not found.")
        
    try:
        # Update Product core fields
        if p_data.name is not None: p.name = p_data.name
        if p_data.brand is not None: p.brand = p_data.brand
        if p_data.categoryId is not None: p.category_id = p_data.categoryId
        if p_data.imageColor is not None: p.image_color = p_data.imageColor
        if p_data.image is not None: p.image = p_data.image
        if p_data.rating is not None: p.rating = p_data.rating
        
        # Update Pricing
        if p.pricing:
            if p_data.price is not None: p.pricing.price = p_data.price
            if p_data.discountPercentage is not None: p.pricing.discount_percentage = p_data.discountPercentage
            
        # Update Inventory
        if p.inventory:
            if p_data.stockQuantity is not None: p.inventory.stock_quantity = p_data.stockQuantity
            if p_data.warehouseLocation is not None: p.inventory.warehouse_location = p_data.warehouseLocation
            
        # Update Description
        if p.description:
            if p_data.longDescription is not None: p.description.long_description = p_data.longDescription
            if p_data.keyFeatures is not None: p.description.key_features = json.dumps(p_data.keyFeatures)
            if p_data.technicalSpecs is not None: p.description.technical_specs = json.dumps(p_data.technicalSpecs)
            
        # Update Embeddings & Recalculate Vector if relevant fields changed
        if p.embedding:
            tags_to_save = json.loads(p.embedding.tags) if p.embedding.tags else []
            if p_data.tags is not None:
                tags_to_save = p_data.tags
                p.embedding.tags = json.dumps(p_data.tags)
                
            # If name, longDescription, or tags updated, regenerate vector embedding
            if p_data.name is not None or p_data.longDescription is not None or p_data.tags is not None:
                long_desc = p_data.longDescription if p_data.longDescription is not None else (p.description.long_description if p.description else "")
                name_val = p_data.name if p_data.name is not None else p.name
                brand_val = p_data.brand if p_data.brand is not None else p.brand
                
                embedding_text = f"{name_val} {brand_val} {long_desc} {' '.join(tags_to_save)}"
                p.embedding.embedding = json.dumps(generate_embedding(embedding_text))
                
        db.commit()
        db.refresh(p)
        return assemble_product_details(p, db)
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error updating product: {str(e)}")

@router.delete("/{id}")
def delete_product(id: str, db: Session = Depends(get_db)):
    p = db.query(Product).filter(Product.id == id).first()
    if not p:
        raise HTTPException(status_code=404, detail=f"Product with ID {id} not found.")
        
    try:
        db.delete(p)
        db.commit()
        return {"success": True, "message": f"Product with ID {id} has been deleted successfully."}
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting product: {str(e)}")

# --- SEMANTIC PRODUCT SEARCH WITH PERSISTENT LOGGING ---

@router.post("/search/semantic", response_model=SemanticSearchResponse)
def semantic_search(request: SemanticSearchRequest, db: Session = Depends(get_db)):
    query = request.query.strip()
    username = request.username.strip() if request.username else "guest_user"
    
    if not query:
        # Fallback to returning all products
        products = db.query(Product).all()
        results = [assemble_product_details(p, db) for p in products]
        return SemanticSearchResponse(results=results, resultsCount=len(results))
        
    # 1. Generate query vector embedding using our high-fidelity service
    query_vector = generate_embedding(query)
    
    # 2. Fetch all product embeddings
    all_embeddings = db.query(ProductEmbedding).all()
    
    scored_products = []
    
    for item in all_embeddings:
        p = db.query(Product).filter(Product.id == item.product_id).first()
        if not p:
            continue
            
        # Parse product vector
        try:
            prod_vector = json.loads(item.embedding)
        except Exception:
            continue
            
        # Calculate Cosine Similarity:
        # Since our generate_embedding normalizes vectors, they are unit vectors.
        # Thus, Cosine Similarity is simply the Dot Product!
        if len(query_vector) == len(prod_vector) and len(query_vector) > 0:
            similarity_score = sum(q * p for q, p in zip(query_vector, prod_vector))
        else:
            similarity_score = 0.0
            
        # Synonyms and keyword boost for perfect matching in natural language queries
        # (e.g. matching "cheap", "gaming", "laptop", "photography", "camera")
        query_words = set(query.lower().replace(",", " ").replace(".", " ").split())
        prod_tags = set(json.loads(item.tags) if item.tags else [])
        
        # Word overlap boost
        overlap = query_words.intersection(prod_tags)
        if overlap:
            similarity_score += 0.2 * len(overlap)
            
        # Exact title word overlap boost
        name_words = set(p.name.lower().split())
        title_overlap = query_words.intersection(name_words)
        if title_overlap:
            similarity_score += 0.3 * len(title_overlap)
            
        # Affordable/price logic boost
        prod_details = assemble_product_details(p, db)
        if "affordable" in query_words or "cheap" in query_words:
            if prod_details.price < 500:
                similarity_score += 0.35
            elif prod_details.price < 100:
                similarity_score += 0.5
        if "expensive" in query_words or "best" in query_words:
            if prod_details.price > 1000:
                similarity_score += 0.25
            if p.rating >= 4.7:
                similarity_score += 0.3
                
        scored_products.append((prod_details, similarity_score))
        
    # 3. Filter products with similarity score > threshold and sort them
    # Sorting by similarity score descending
    scored_products.sort(key=lambda x: x[1], reverse=True)
    
    # Keep top 12 ranked matches
    top_matches = [item[0] for item in scored_products if item[1] > 0.05][:12]
    
    # 4. PERSIST SEARCH QUERY TO SQL USER SEARCH LOGS (Migrated from MongoDB)
    try:
        now = datetime.utcnow().isoformat()
        log = UserSearchLog(
            username=username,
            query=query,
            timestamp=now,
            results_count=len(top_matches)
        )
        db.add(log)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"⚠️ Warning: Failed to write user search logs: {e}")
        
    return SemanticSearchResponse(
        results=top_matches,
        resultsCount=len(top_matches)
    )

# --- RECENT SEARCH LOGS ---

@router.get("/logs/search", response_model=List[SearchLogResponse])
def get_search_logs(db: Session = Depends(get_db)):
    return db.query(UserSearchLog).order_by(UserSearchLog.id.desc()).limit(20).all()
