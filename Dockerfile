# Dockerfile pour le Dashboard CHU Paris Centre
FROM python:3.9-slim

# Installation des dépendances système
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Répertoire de travail
WORKDIR /app

# Copier les requirements et installer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le projet
COPY . .

# Créer les répertoires nécessaires
RUN mkdir -p data models results logs

# Exposer les ports
EXPOSE 8000 8501

# Script de démarrage
COPY start.sh /start.sh
RUN chmod +x /start.sh

# Point d'entrée
CMD ["/start.sh"]
