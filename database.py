import sqlite3

def init_db():
    conn = sqlite3.connect("images.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        input_image TEXT,
        output_image TEXT,
        objects TEXT
    )
    """)

    conn.commit()
    conn.close()


def insert_data(input_img, output_img, objects):
    conn = sqlite3.connect("images.db")
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO detections (input_image, output_image, objects) VALUES (?, ?, ?)",
        (input_img, output_img, objects)
    )

    conn.commit()
    conn.close()