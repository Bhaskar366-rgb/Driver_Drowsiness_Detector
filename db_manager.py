import sqlite3
from datetime import datetime

def init_db():
    conn = sqlite3.connect('safety.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS drivers (driver_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS incident_logs (log_id INTEGER PRIMARY KEY AUTOINCREMENT, driver_id INTEGER, timestamp TEXT, ear_value REAL)''')
    conn.commit()
    conn.close()

def log_incident(driver_id, ear_value):
    conn = sqlite3.connect('safety.db')
    c = conn.cursor()
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO incident_logs (driver_id, timestamp, ear_value) VALUES (?, ?, ?)", (driver_id, current_time, ear_value))
    conn.commit()
    conn.close()