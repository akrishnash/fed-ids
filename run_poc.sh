#!/bin/bash
# Federated Learning IDS PoC — Satellite Ground Station Anomaly Detection
set -e
cd "$(dirname "$0")"

echo "==================================================="
echo " FL-IDS PoC — KDDCup99 / FedAvg / 3 Stations"
echo "==================================================="

echo ""
echo "[1/4] Installing dependencies..."
pip install "flwr>=1.0,<2.0" scikit-learn pandas numpy matplotlib -q

echo ""
echo "[2/4] Preparing non-IID station data..."
python data_prep.py

echo ""
echo "[3/4] Starting FL server (10 rounds)..."
python server.py &
SERVER_PID=$!

# Give server time to bind port
sleep 4

echo ""
echo "[3/4] Starting 3 station clients..."
python client.py --station a &
CLIENT_A=$!
python client.py --station b &
CLIENT_B=$!
python client.py --station c &
CLIENT_C=$!

echo "      Server PID=$SERVER_PID  Clients: A=$CLIENT_A B=$CLIENT_B C=$CLIENT_C"
echo ""
echo "[3/4] Waiting for federated training to complete..."
wait $CLIENT_A $CLIENT_B $CLIENT_C
wait $SERVER_PID 2>/dev/null || true

echo ""
echo "[4/4] FL training complete!"
echo "      Run: python evaluate.py"
echo "==================================================="
