#!/usr/bin/env python3
# v2v_server.py
"""
Simple TCP relay server for V2V messages.
Each client sends JSON messages; server broadcasts to all other clients.
"""

import socket
import threading

HOST = "0.0.0.0"
PORT = 9999

clients = []
clients_lock = threading.Lock()

def handle_client(conn, addr):
    print(f"✅ New connection from {addr}")
    conn.settimeout(1.0)
    try:
        while True:
            try:
                data = conn.recv(4096)
            except socket.timeout:
                continue
            if not data:
                break
            # Broadcast raw data to all other clients
            with clients_lock:
                for c in list(clients):
                    if c is not conn:
                        try:
                            c.sendall(data)
                        except Exception:
                            try:
                                c.close()
                            except:
                                pass
                            clients.remove(c)
    except Exception as e:
        print(f"❌ Client {addr} error: {e}")
    finally:
        with clients_lock:
            if conn in clients:
                clients.remove(conn)
        try:
            conn.close()
        except:
            pass
        print(f"❌ Client {addr} disconnected")

def main():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(32)
    print(f"🚦 V2V Server running on {HOST}:{PORT}")
    try:
        while True:
            conn, addr = srv.accept()
            with clients_lock:
                clients.append(conn)
            t = threading.Thread(target=handle_client, args=(conn, addr), daemon=True)
            t.start()
    except KeyboardInterrupt:
        print("Stopping server...")
    finally:
        with clients_lock:
            for c in clients:
                try:
                    c.close()
                except:
                    pass
        srv.close()

if __name__ == "__main__":
    main()
