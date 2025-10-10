# Deployment Guide

This guide covers different deployment options for the Traffic Signal Control System.

## Quick Start (Local Development)

1. **Clone and Setup**
```bash
git clone <your-repo-url>
cd traffic-signal-control
pip install -r requirements.txt
```

2. **Run Demo**
```bash
python run_demo.py
```

3. **Access Dashboard**
Open http://localhost:5000 in your browser

## Production Deployment Options

### Option 1: Docker Deployment (Recommended)

1. **Build and Run with Docker Compose**
```bash
docker-compose up -d
```

2. **Access Application**
- Dashboard: http://localhost:5000
- With nginx (production profile): http://localhost

3. **Stop Services**
```bash
docker-compose down
```

### Option 2: Manual Production Setup

1. **Install Dependencies**
```bash
pip install -r requirements.txt
pip install gunicorn  # Production WSGI server
```

2. **Train Models**
```bash
python train_agent.py --agent all --episodes 1000
```

3. **Run with Gunicorn**
```bash
gunicorn --worker-class eventlet -w 1 --bind 0.0.0.0:5000 app:app
```

### Option 3: Cloud Deployment

#### Heroku Deployment

1. **Create Heroku App**
```bash
heroku create your-traffic-control-app
```

2. **Add Procfile**
```
web: gunicorn --worker-class eventlet -w 1 --bind 0.0.0.0:$PORT app:app
```

3. **Deploy**
```bash
git push heroku main
```

#### AWS EC2 Deployment

1. **Launch EC2 Instance**
- Use Ubuntu 20.04 LTS
- Open ports 22 (SSH) and 5000 (HTTP)

2. **Setup on EC2**
```bash
sudo apt update
sudo apt install python3-pip git
git clone <your-repo-url>
cd traffic-signal-control
pip3 install -r requirements.txt
```

3. **Run with Screen**
```bash
screen -S traffic-control
python3 app.py
# Press Ctrl+A, then D to detach
```

#### Google Cloud Run

1. **Build Container**
```bash
gcloud builds submit --tag gcr.io/PROJECT-ID/traffic-control
```

2. **Deploy**
```bash
gcloud run deploy --image gcr.io/PROJECT-ID/traffic-control --platform managed
```

## Environment Variables

Set these environment variables for production:

```bash
export FLASK_ENV=production
export SECRET_KEY=your-secret-key-here
export MODEL_PATH=/path/to/models
export DATA_PATH=/path/to/data
```

## Performance Optimization

### For High Traffic

1. **Use Multiple Workers**
```bash
gunicorn --workers 4 --worker-class eventlet app:app
```

2. **Add Redis for Session Storage**
```bash
pip install redis flask-session
```

3. **Use Nginx as Reverse Proxy**
```nginx
server {
    listen 80;
    server_name your-domain.com;
    
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### For Large Scale Simulations

1. **Increase Memory Limits**
```bash
export MEMORY_LIMIT=4G
```

2. **Use GPU for Training**
```python
# In train_agent.py, add:
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)
```

## Monitoring and Logging

### Application Monitoring

1. **Add Health Checks**
```bash
curl http://localhost:5000/api/status
```

2. **Log Monitoring**
```bash
tail -f logs/app.log
```

### System Monitoring

1. **Resource Usage**
```bash
htop
nvidia-smi  # For GPU usage
```

2. **Docker Monitoring**
```bash
docker stats
docker logs traffic-signal-control_traffic-control_1
```

## Security Considerations

### Production Security

1. **Use HTTPS**
```bash
# With Let's Encrypt
sudo certbot --nginx -d your-domain.com
```

2. **Firewall Configuration**
```bash
sudo ufw allow 22
sudo ufw allow 80
sudo ufw allow 443
sudo ufw enable
```

3. **Environment Variables**
```bash
# Never commit secrets to git
echo "SECRET_KEY=your-secret-key" >> .env
```

### API Security

1. **Rate Limiting**
```python
from flask_limiter import Limiter
limiter = Limiter(app, key_func=get_remote_address)
```

2. **CORS Configuration**
```python
from flask_cors import CORS
CORS(app, origins=['https://your-domain.com'])
```

## Backup and Recovery

### Data Backup

1. **Model Backup**
```bash
# Backup trained models
tar -czf models-backup-$(date +%Y%m%d).tar.gz models/
```

2. **Database Backup** (if using database)
```bash
# For PostgreSQL
pg_dump traffic_control > backup.sql
```

### Automated Backups

```bash
# Add to crontab
0 2 * * * /path/to/backup-script.sh
```

## Troubleshooting

### Common Issues

1. **Port Already in Use**
```bash
lsof -i :5000
kill -9 <PID>
```

2. **Memory Issues**
```bash
# Reduce model complexity or batch size
export BATCH_SIZE=16
export MEMORY_SIZE=1000
```

3. **GPU Issues**
```bash
# Check CUDA installation
nvidia-smi
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Performance Issues

1. **Slow Training**
- Reduce episode length
- Use smaller neural networks
- Increase batch size if memory allows

2. **Dashboard Lag**
- Reduce update frequency
- Limit data points in charts
- Use data compression

## Scaling

### Horizontal Scaling

1. **Load Balancer Setup**
```nginx
upstream traffic_control {
    server 127.0.0.1:5000;
    server 127.0.0.1:5001;
    server 127.0.0.1:5002;
}
```

2. **Database Separation**
- Use external database for shared state
- Implement session storage

### Vertical Scaling

1. **Increase Resources**
- More CPU cores
- More RAM
- GPU acceleration

2. **Optimize Code**
- Profile bottlenecks
- Use compiled extensions
- Implement caching

## Maintenance

### Regular Tasks

1. **Update Dependencies**
```bash
pip install --upgrade -r requirements.txt
```

2. **Clean Old Data**
```bash
find data/ -name "*.json" -mtime +30 -delete
```

3. **Model Retraining**
```bash
# Schedule periodic retraining
python train_agent.py --episodes 500
```

### Health Monitoring

1. **Automated Health Checks**
```bash
#!/bin/bash
response=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:5000/api/status)
if [ $response != "200" ]; then
    echo "Service is down, restarting..."
    systemctl restart traffic-control
fi
```

2. **Log Rotation**
```bash
# Add to logrotate
/var/log/traffic-control/*.log {
    daily
    rotate 7
    compress
    delaycompress
    missingok
    notifempty
}
```