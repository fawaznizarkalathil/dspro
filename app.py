from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import pandas as pd
import numpy as np
import io, base64, os
from datetime import datetime, timedelta

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from collections import Counter

app = Flask(__name__, template_folder='.')

# -------------------------------------------------------
# SESSION & AUTHENTICATION
# -------------------------------------------------------
# simple username/password stored in environment for demo
app.secret_key = os.environ.get('SECRET_KEY', 'change_this_secret')
VALID_USER = os.environ.get('APP_USER', 'admin')
VALID_PASS = os.environ.get('APP_PASS', 'password')

# helper to check login status
@app.before_request
def require_login():
    # static files allowed
    if request.endpoint in ('login', 'static'):
        return None
    if not session.get('logged_in'):
        return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        user = request.form.get('username')
        pw = request.form.get('password')
        if user == VALID_USER and pw == VALID_PASS:
            session['logged_in'] = True
            return redirect(url_for('index'))
        else:
            error = 'Invalid credentials'
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


# -------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------

DATA_PATH = "events.csv"
PRODUCTS_PATH = "products.csv"

# Global variables
df = None
products_df = None
user_item_matrix = None
item_similarity = None

# prediction model for customers
customer_model = None
customer_features = None

# -------------------------------------------------------
# DATA LOADING AND CLEANING
# -------------------------------------------------------

def load_data(path):
    """Load and clean dataset"""
    df = pd.read_csv(path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df['transactionid'] = df['transactionid'].fillna(0)
    df = df.drop_duplicates()
    df = df[df['itemid'] > 0]
    df = df[df['visitorid'] > 0]
    df['date'] = df['timestamp'].dt.date
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.day_name()
    
    # Enhanced interaction weights
    df['interaction'] = df['event'].map({
        'view': 1,
        'addtocart': 3,
        'transaction': 5
    })
    
    return df


def load_products():
    """Load or generate product catalog"""
    if os.path.exists(PRODUCTS_PATH):
        return pd.read_csv(PRODUCTS_PATH)
    else:
        # Generate sample product data
        unique_items = df['itemid'].unique()[:500]
        
        categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books', 
                     'Toys', 'Beauty', 'Automotive', 'Food', 'Health']
        
        products = []
        for item_id in unique_items:
            products.append({
                'itemid': item_id,
                'product_name': f'Product {item_id}',
                'category': np.random.choice(categories),
                'price': round(np.random.uniform(10, 500), 2),
                'rating': round(np.random.uniform(3.0, 5.0), 1),
                'stock': np.random.randint(0, 1000)
            })
        
        products_df = pd.DataFrame(products)
        products_df.to_csv(PRODUCTS_PATH, index=False)
        return products_df


def build_recommender():
    """Create user-item matrix and similarity matrix"""
    global user_item_matrix, item_similarity
    
    # Get top users and items for computational efficiency
    top_users = df['visitorid'].value_counts().head(2000).index
    top_items = df['itemid'].value_counts().head(2000).index
    
    sample = df[
        df['visitorid'].isin(top_users) &
        df['itemid'].isin(top_items)
    ]
    
    # Create user-item matrix with interaction weights
    user_item_matrix = sample.pivot_table(
        index='visitorid',
        columns='itemid',
        values='interaction',
        aggfunc='sum',  # Changed to sum for weighted interactions
        fill_value=0
    )
    
    # Calculate item similarity
    similarity = cosine_similarity(user_item_matrix.T)
    
    item_similarity = pd.DataFrame(
        similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )


def ensure_data():
    """Ensure dataset is loaded"""
    global df, products_df
    
    if df is None:
        if not os.path.exists(DATA_PATH):
            return False
        
        df = load_data(DATA_PATH)
        products_df = load_products()
        build_recommender()
        build_customer_model()
    
    return True


def build_customer_model():
    """Train a simple logistic regression model to predict whether a user
    is likely to make a purchase within the next 30 days. We restrict
    training to the top-N most active users to keep things fast on large
    datasets; if training fails we fall back to a dummy model (always 0)."""
    global customer_model, customer_features
    if df is None:
        return

    try:
        # sample the most active users for efficiency
        top_users = df['visitorid'].value_counts().head(5000).index
        sample = df[df['visitorid'].isin(top_users)]

        # aggregate statistics per user
        user_stats = sample.groupby('visitorid').agg(
            total_interactions=('event', 'count'),
            unique_items=('itemid', 'nunique'),
            total_purchases=('transactionid', lambda x: (x > 0).sum())
        )

        # recency feature (days since last event for each user)
        last_visit = sample.groupby('visitorid')['timestamp'].max()
        user_stats['days_since_last_visit'] = last_visit.apply(lambda x: (pd.Timestamp.now() - x).days)

        cutoff = df['timestamp'].max() - timedelta(days=30)
        recent_purchases = df[df['timestamp'] >= cutoff].groupby('visitorid')['transactionid']
        label_series = recent_purchases.count().apply(lambda x: 1 if x > 0 else 0)
        user_stats['label'] = label_series.reindex(user_stats.index, fill_value=0)

        features = user_stats[['total_interactions', 'unique_items', 'total_purchases', 'days_since_last_visit']]
        labels = user_stats['label']

        if len(features) >= 10:
            customer_model = LogisticRegression(max_iter=1000)
            customer_model.fit(features, labels)
            customer_features = features
        else:
            # not enough data to train
            customer_model = LogisticRegression()
            customer_model.classes_ = np.array([0,1])
            customer_model.coef_ = np.zeros((1,4))
            customer_model.intercept_ = np.zeros(1)
            customer_features = features
    except Exception as e:
        # on any failure, fall back to a dummy classifier
        print("Warning: customer model training failed:", e)
        customer_model = LogisticRegression()
        customer_model.classes_ = np.array([0,1])
        customer_model.coef_ = np.zeros((1,4))
        customer_model.intercept_ = np.zeros(1)
        customer_features = None


# -------------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------------

def fig_to_base64(fig):
    """Convert matplotlib figure to base64 string"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    buf.seek(0)
    img = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return img


def get_product_info(item_ids):
    """Get product information for given item IDs.  If the product
    catalog doesn't contain an item, fall back to a minimal record with
    the ID only so that recommendations still display something."""
    prods = []
    if products_df is None:
        # no catalog at all, just return ids
        return [{'itemid': int(i)} for i in item_ids]

    for item_id in item_ids:
        product = products_df[products_df['itemid'] == item_id]
        if not product.empty:
            row = product.iloc[0]
            prods.append({
                'itemid': int(item_id),
                'name': row.get('product_name', f'Item {item_id}'),
                'category': row.get('category', None),
                'price': float(row.get('price', 0)),
                'rating': float(row.get('rating', 0)),
                'stock': int(row.get('stock', 0))
            })
        else:
            prods.append({'itemid': int(item_id)})
    return prods


# -------------------------------------------------------
# ROUTES
# -------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# -------------------------------------------------------
# OVERVIEW API - Enhanced
# -------------------------------------------------------

@app.route("/api/overview")
def overview():
    if not ensure_data():
        return jsonify({"error": "events.csv not found"}), 404
    
    counts = df['event'].value_counts()
    transactions = df[df['transactionid'] > 0]
    
    # Calculate metrics
    views = counts.get('view', 0)
    add_to_cart = counts.get('addtocart', 0)
    purchases = len(transactions)
    
    conversion_rate = round(purchases / views * 100, 2) if views > 0 else 0
    cart_abandonment = round((add_to_cart - purchases) / add_to_cart * 100, 2) if add_to_cart > 0 else 0
    
    # Revenue metrics
    total_revenue = purchases * 150  # Estimated average order value
    avg_order_value = 150
    
    # Recent activity (last 7 days)
    recent = df[df['date'] >= (df['date'].max() - timedelta(days=7))]
    
    return jsonify({
        "total_events": int(len(df)),
        "unique_users": int(df['visitorid'].nunique()),
        "unique_items": int(df['itemid'].nunique()),
        "total_transactions": int(purchases),
        "conversion_rate": conversion_rate,
        "cart_abandonment_rate": cart_abandonment,
        "total_revenue": total_revenue,
        "avg_order_value": avg_order_value,
        "recent_activity_7d": int(len(recent)),
        "event_counts": counts.to_dict(),
        "date_range": {
            "start": str(df['date'].min()),
            "end": str(df['date'].max())
        }
    })


# -------------------------------------------------------
# CHARTS
# -------------------------------------------------------

@app.route("/api/chart/events")
def chart_events():
    if not ensure_data():
        return jsonify({"error": "Data not found"}), 404
    
    counts = df['event'].value_counts()
    
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#667eea', '#764ba2', '#f093fb']
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_title("Event Distribution", fontsize=16, fontweight='bold')
    ax.set_xlabel("Event Type", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    
    # Add value labels on bars
    for i, v in enumerate(counts.values):
        ax.text(i, v, f'{v:,}', ha='center', va='bottom')
    
    plt.tight_layout()
    return jsonify({"image": fig_to_base64(fig)})


@app.route("/api/chart/timeseries")
def chart_timeseries():
    if not ensure_data():
        return jsonify({"error": "Data not found"}), 404
    
    daily = df.groupby('date')['event'].count()
    
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily.index, daily.values, linewidth=2, color='#667eea', marker='o')
    ax.fill_between(daily.index, daily.values, alpha=0.3, color='#667eea')
    ax.set_title("Daily Activity Trend", fontsize=16, fontweight='bold')
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Number of Events", fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    return jsonify({"image": fig_to_base64(fig)})


@app.route("/api/chart/top_items")
def chart_top_items():
    if not ensure_data():
        return jsonify({"error": "Data not found"}), 404
    
    top = df[df['event']=="view"]['itemid'].value_counts().head(10)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(top)))
    ax.barh(top.index.astype(str), top.values, color=colors)
    ax.set_title("Top 10 Most Viewed Products", fontsize=16, fontweight='bold')
    ax.set_xlabel("Number of Views", fontsize=12)
    ax.set_ylabel("Product ID", fontsize=12)
    
    # Add value labels
    for i, v in enumerate(top.values):
        ax.text(v, i, f' {v:,}', va='center')
    
    plt.tight_layout()
    return jsonify({"image": fig_to_base64(fig)})


@app.route("/api/chart/hourly")
def chart_hourly():
    if not ensure_data():
        return jsonify({"error": "Data not found"}), 404
    
    hourly = df.groupby('hour')['event'].count()
    
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(hourly.index, hourly.values, color='steelblue', edgecolor='navy', alpha=0.7)
    ax.set_title("Activity by Hour of Day", fontsize=16, fontweight='bold')
    ax.set_xlabel("Hour (24-hour format)", fontsize=12)
    ax.set_ylabel("Number of Events", fontsize=12)
    ax.set_xticks(range(0, 24))
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    return jsonify({"image": fig_to_base64(fig)})


@app.route("/api/chart/funnel")
def chart_funnel():
    """Purchase funnel visualization"""
    if not ensure_data():
        return jsonify({"error": "Data not found"}), 404
    
    views = len(df[df['event'] == 'view'])
    carts = len(df[df['event'] == 'addtocart'])
    purchases = len(df[df['event'] == 'transaction'])
    
    stages = ['Views', 'Add to Cart', 'Purchase']
    values = [views, carts, purchases]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#4CAF50', '#FFC107', '#F44336']
    
    y_pos = np.arange(len(stages))
    ax.barh(y_pos, values, color=colors, edgecolor='black', linewidth=1.5)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(stages)
    ax.set_xlabel('Number of Events', fontsize=12)
    ax.set_title('Purchase Funnel Analysis', fontsize=16, fontweight='bold')
    
    # Add percentage labels
    for i, (stage, value) in enumerate(zip(stages, values)):
        percentage = (value / views * 100) if views > 0 else 0
        ax.text(value, i, f'  {value:,} ({percentage:.1f}%)', va='center', fontsize=11)
    
    plt.tight_layout()
    return jsonify({"image": fig_to_base64(fig)})


@app.route("/api/chart/category")
def chart_category():
    """Category performance"""
    if not ensure_data():
        return jsonify({"error": "Data not found"}), 404
    
    # Merge with products to get categories
    merged = df.merge(products_df[['itemid', 'category']], on='itemid', how='left')
    category_counts = merged['category'].value_counts().head(8)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%',
           startangle=90, colors=plt.cm.Set3.colors)
    ax.set_title('Sales Distribution by Category', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    return jsonify({"image": fig_to_base64(fig)})


# -------------------------------------------------------
# RECOMMENDATION SYSTEM - Enhanced
# -------------------------------------------------------

@app.route("/api/recommend", methods=["POST"])
def recommend():
    if not ensure_data():
        return jsonify({"error": "Data not loaded"}), 500
    
    data = request.json
    user_id = int(data.get("user_id"))
    n = int(data.get("n", 5))
    
    if user_id not in user_item_matrix.index:
        # Return trending items for new users
        trending = df['itemid'].value_counts().head(n).index.tolist()
        products = get_product_info(trending)
        return jsonify({
            "user_id": user_id,
            "type": "trending",
            "recommendations": products
        })
    
    # Get user's interaction history
    user_vector = user_item_matrix.loc[user_id]
    interacted_items = user_vector[user_vector > 0].index
    
    # Calculate recommendation scores
    scores = item_similarity[interacted_items].sum(axis=1)
    scores = scores.drop(interacted_items, errors='ignore')
    
    # Get top N recommendations
    recommendations = scores.sort_values(ascending=False).head(n)
    
    # Get product details
    recommended_items = recommendations.index.tolist()
    products = get_product_info(recommended_items)
    
    # Add scores to products
    for product in products:
        item_id = product['itemid']
        if item_id in recommendations.index:
            product['score'] = round(float(recommendations[item_id]), 4)
    
    return jsonify({
        "user_id": user_id,
        "type": "personalized",
        "recommendations": products
    })


@app.route("/api/trending")
def trending_products():
    """Get trending products in last 7 days"""
    if not ensure_data():
        return jsonify([])
    
    # Get recent data
    recent = df[df['date'] >= (df['date'].max() - timedelta(days=7))]
    trending = recent['itemid'].value_counts().head(10).index.tolist()
    
    products = get_product_info(trending)
    return jsonify(products)


# -------------------------------------------------------
# DATA ACCESS ENDPOINTS
# -------------------------------------------------------

@app.route("/api/rows")
def get_rows():
    """Return a limited slice of the events data for the explorer page."""
    if not ensure_data():
        return jsonify([])
    # convert timestamp to string for JSON serialization
    tmp = df[['timestamp','visitorid','event','itemid','transactionid']].copy()
    tmp['timestamp'] = tmp['timestamp'].astype(str)
    # limit to first 50k rows to avoid huge payloads
    return jsonify(tmp.head(50000).to_dict(orient='records'))


@app.route("/api/similar/<int:item_id>")
def similar_items(item_id):
    """Get similar items to a given product"""
    if not ensure_data():
        return jsonify([])
    
    if item_id not in item_similarity.index:
        return jsonify({"error": "Item not found"}), 404
    
    # Get similar items
    similar = item_similarity[item_id].sort_values(ascending=False)[1:6]
    similar_ids = similar.index.tolist()
    
    products = get_product_info(similar_ids)
    
    # Add similarity scores
    for product in products:
        item = product['itemid']
        if item in similar.index:
            product['similarity'] = round(float(similar[item]), 4)
    
    return jsonify(products)


# -------------------------------------------------------
# ANALYTICS ENDPOINTS
# -------------------------------------------------------

@app.route("/api/users")
def users():
    if not ensure_data():
        return jsonify([])
    
    users = user_item_matrix.index[:100].tolist()
    return jsonify([int(u) for u in users])


@app.route("/api/user/<int:user_id>/history")
def user_history(user_id):
    """Get user interaction history"""
    if not ensure_data():
        return jsonify([])
    
    user_data = df[df['visitorid'] == user_id].sort_values('timestamp', ascending=False)
    
    history = []
    for _, row in user_data.head(20).iterrows():
        history.append({
            'timestamp': str(row['timestamp']),
            'event': row['event'],
            'itemid': int(row['itemid']),
            'transactionid': int(row['transactionid']) if row['transactionid'] > 0 else None
        })
    
    return jsonify(history)


@app.route("/api/user/<int:user_id>/preferences")
def user_preferences(user_id):
    """Analyze user preferences and behavior patterns"""
    if not ensure_data():
        return jsonify({"error": "Data not loaded"}), 500
    
    user_data = df[df['visitorid'] == user_id]
    
    if user_data.empty:
        return jsonify({"error": "User not found"}), 404
    
    # Basic stats
    total_interactions = len(user_data)
    unique_items = user_data['itemid'].nunique()
    first_visit = user_data['timestamp'].min()
    last_visit = user_data['timestamp'].max()
    
    # Event breakdown
    event_counts = user_data['event'].value_counts().to_dict()
    
    # Time preferences
    user_data['hour'] = user_data['timestamp'].dt.hour
    user_data['day_of_week'] = user_data['timestamp'].dt.day_name()
    
    # Hourly activity
    hourly_activity = user_data.groupby('hour')['event'].count().to_dict()
    
    # Day of week activity
    daily_activity = user_data.groupby('day_of_week')['event'].count().to_dict()
    
    # Category preferences (if products data available)
    category_prefs = {}
    if products_df is not None:
        merged = user_data.merge(products_df[['itemid', 'category']], on='itemid', how='left')
        category_prefs = merged['category'].value_counts().head(5).to_dict()
    
    # Purchase behavior
    purchases = user_data[user_data['transactionid'] > 0]
    total_purchases = len(purchases)
    avg_purchase_value = total_purchases * 150  # Estimated average order value
    
    # Recency analysis
    days_since_last_visit = (pd.Timestamp.now() - last_visit).days
    
    # Engagement score (simple heuristic)
    engagement_score = min(100, (total_interactions * 2) + (unique_items * 5) + (total_purchases * 10))
    
    preferences = {
        "user_id": user_id,
        "basic_stats": {
            "total_interactions": total_interactions,
            "unique_items_viewed": unique_items,
            "total_purchases": total_purchases,
            "first_visit": str(first_visit),
            "last_visit": str(last_visit),
            "days_since_last_visit": days_since_last_visit,
            "engagement_score": engagement_score
        },
        "event_breakdown": event_counts,
        "time_preferences": {
            "hourly_activity": hourly_activity,
            "daily_activity": daily_activity,
            "most_active_hour": max(hourly_activity, key=hourly_activity.get) if hourly_activity else None,
            "most_active_day": max(daily_activity, key=daily_activity.get) if daily_activity else None
        },
        "category_preferences": category_prefs,
        "purchase_behavior": {
            "total_purchases": total_purchases,
            "estimated_total_spent": avg_purchase_value,
            "avg_order_value": avg_purchase_value / max(total_purchases, 1)
        }
    }
    
    return jsonify(preferences)


@app.route("/api/user/<int:user_id>/predict")
def user_prediction(user_id):
    """Return a probability that the given user will make a purchase in the
    next 30 days according to a simple logistic regression model."""
    if not ensure_data():
        return jsonify({"error": "Data not loaded"}), 500
    
    global customer_model
    if customer_model is None:
        return jsonify({"error": "Prediction model not available"}), 500
    
    # build feature vector for this user
    user_data = df[df['visitorid'] == user_id]
    if user_data.empty:
        return jsonify({"error": "User not found"}), 404
    
    total_interactions = len(user_data)
    unique_items = user_data['itemid'].nunique()
    total_purchases = (user_data['transactionid'] > 0).sum()
    last_visit = user_data['timestamp'].max()
    days_since_last_visit = (pd.Timestamp.now() - last_visit).days
    
    feature_vec = np.array([[
        total_interactions,
        unique_items,
        total_purchases,
        days_since_last_visit
    ]])

    prob = customer_model.predict_proba(feature_vec)[0][1]
    label = customer_model.predict(feature_vec)[0]

    # also generate top-3 item recommendations as "likely to buy"
    rec_items = []
    if user_id in user_item_matrix.index:
        user_vector = user_item_matrix.loc[user_id]
        interacted = user_vector[user_vector > 0].index
        scores = item_similarity[interacted].sum(axis=1)
        scores = scores.drop(interacted, errors='ignore')
        top = scores.sort_values(ascending=False).head(3)
        rec_items = get_product_info(top.index.tolist())
        for prod in rec_items:
            iid = prod['itemid']
            if iid in top.index:
                prod['score'] = round(float(top[iid]),4)

    return jsonify({
        "user_id": user_id,
        "purchase_probability_30d": round(float(prob), 4),
        "likely_to_purchase": bool(label),
        "likely_items": rec_items
    })


if __name__ == "__main__":
    # start the Flask app when run as a script
    app.run(debug=True, host='0.0.0.0', port=5000)
