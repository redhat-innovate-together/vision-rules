#!/bin/bash
# SSL Certificate Setup Script for Vision RAG Project

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$PROJECT_DIR/.env"

echo "🔧 Setting up SSL certificates for Vision RAG project..."

# Check if ca-complete.pem exists
if [ ! -f "$PROJECT_DIR/ca-complete.pem" ]; then
    echo "❌ ca-complete.pem not found in project directory"
    echo "📁 Please copy your certificate file to: $PROJECT_DIR/ca-complete.pem"
    echo
    echo " On macOS, you can use the following command to bundle up the certificates your system trusts:"
    echo "   security find-certificate -a -p /System/Library/Keychains/SystemRootCertificates.keychain > modules/vision-rules/ca-complete.pem"
    exit 1
fi

echo "✅ Found ca-complete.pem"

# Create or update .env file
echo "📝 Updating .env file..."

# Remove existing SSL certificate entries
if [ -f "$ENV_FILE" ]; then
    grep -v "^REQUESTS_CA_BUNDLE=" "$ENV_FILE" | grep -v "^SSL_CERT_FILE=" > "$ENV_FILE.tmp" || true
    mv "$ENV_FILE.tmp" "$ENV_FILE"
fi

# Add SSL certificate entries
echo "" >> "$ENV_FILE"
echo "# SSL Certificate Configuration (auto-generated)" >> "$ENV_FILE"
echo "REQUESTS_CA_BUNDLE=$PROJECT_DIR/ca-complete.pem" >> "$ENV_FILE"
echo "SSL_CERT_FILE=$PROJECT_DIR/ca-complete.pem" >> "$ENV_FILE"

echo "✅ SSL certificate environment variables configured in .env"
echo ""
echo "🚀 SSL setup complete! You can now run the application with:"
echo "   uv run streamlit run app.py"
echo ""
echo "📄 Environment variables set:"
echo "   REQUESTS_CA_BUNDLE=$PROJECT_DIR/ca-complete.pem"
echo "   SSL_CERT_FILE=$PROJECT_DIR/ca-complete.pem"
