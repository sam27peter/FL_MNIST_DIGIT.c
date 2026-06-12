import subprocess
import time
import os
import sys

def clear_port_8080():
    try:
        import psutil
        for proc in psutil.process_iter(['pid', 'name']):
            try:
                for conns in proc.net_connections(kind='inet'):
                    if conns.laddr.port == 8080:
                        proc.terminate()
            except (psutil.AccessDenied, psutil.NoSuchProcess, AttributeError):
                continue
    except Exception:
        if os.name == 'nt':
            os.system("Stop-Process -Id (Get-NetTCPConnection -LocalPort 8080).OwningProcess -Force 2>$null")

def run_experiment():
    print("\n⚡ DECOUPLED FEDERATED ORCHESTRATION HUB")
    print("1. Run FedAvg  + IID Data")
    print("2. Run FedAvg  + Non-IID Data")
    print("3. Run FedProx + IID Data")
    print("4. Run FedProx + Non-IID Data")
    
    selection = input("\nChoose experiment matrix pathway (1-4): ")
    
    routes = {
        "1": ("server/server_fedavg.py", "IID", "FedAvg"),
        "2": ("server/server_fedavg.py", "Non-IID", "FedAvg"),
        "3": ("server/server_fedprox.py", "IID", "FedProx"),
        "4": ("server/server_fedprox.py", "Non-IID", "FedProx"),
    }
    
    if selection not in routes:
        print("❌ Choice out of bounds.")
        return
        
    server_script, data_mode, algo_mode = routes[selection]
    
    print(f"\n🎬 Deploying Target Infrastructure: {algo_mode} over {data_mode}...")
    clear_port_8080()
    time.sleep(1)
    
    # 💡 THE FIX: Clone your current environment and explicitly point PYTHONPATH to the project root
    custom_env = os.environ.copy()
    custom_env["PYTHONPATH"] = os.getcwd()
    
    # Pass the env package to the server process
    server_proc = subprocess.Popen([sys.executable, server_script, data_mode], env=custom_env)
    time.sleep(3) 
    
    # Pass the env package to all client processes
    client_processes = []
    for i in range(5):
        print(f"👤 Starting Client Worker Node {i+1}...")
        p = subprocess.Popen([sys.executable, "clients/client.py", str(i), data_mode, algo_mode], env=custom_env)
        client_processes.append(p)
        
    print(f"\n🟢 Pipeline fully online! Tracking {algo_mode} [{data_mode}] performance indices...\n")
    server_proc.wait()
    
    for p in client_processes:
        p.terminate()
    print("\n🏁 Orchestration iteration successfully closed.")

if __name__ == "__main__":
    run_experiment()