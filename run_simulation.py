import subprocess
import time
import sys

# 🎛️ FLIP THE SWITCH HERE TO COMPARE PERFORMANCES
# Set this to "IID" or "Non-IID" to see the charts change completely!
DISTRIBUTION_TYPE = "Non-IID" 

def main():
    print(f"🎬 Starting Federated Learning Simulation Environment [{DISTRIBUTION_TYPE}]...")
    
    # 1. Boot up the Central Server Hub
    print("📡 Launching Flower Server...")
    server_process = subprocess.Popen(
        [sys.executable, "server/server.py"],
        stdout=None, # Prints server output directly to this terminal
        stderr=subprocess.STDOUT
    )
    
    # Give the server 3 seconds to spin up and bind to port 8080
    time.time_sleep = time.sleep(3)
    
    # 2. Automatically launch all 5 clients in background threads
    client_processes = []
    for client_id in range(5):
        print(f"👤 Launching Client Node {client_id + 1} of 5...")
        
        # Build the exact command inline execution you ran earlier
        client_cmd = f"from clients.client import start_client_instance; start_client_instance({client_id}, '{DISTRIBUTION_TYPE}')"
        
        proc = subprocess.Popen(
            [sys.executable, "-c", client_cmd],
            stdout=subprocess.DEVNULL, # Mutes background network noise to keep your terminal clean
            stderr=subprocess.STDOUT
        )
        client_processes.append(proc)
        time.sleep(0.5) # Slight stagger so they don't corrupt CPU scheduling
        
    print("\n🟢 All nodes active! Watch your server logs for live metrics updates below:\n")
    
    # Keep the master launcher alive until the server finishes its 5 training rounds
    try:
        server_process.wait()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down all simulation instances gracefully...")
        server_process.terminate()
        for p in client_processes:
            p.terminate()

if __name__ == "__main__":
    main()