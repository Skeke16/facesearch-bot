import os, sqlite3
from pathlib import Path
import numpy as np

class Store:
    def __init__(self, db_path, photo_dir):
        self.db_path=str(db_path); self.photo_dir=Path(photo_dir)
        Path(self.db_path).parent.mkdir(parents=True,exist_ok=True); self.photo_dir.mkdir(parents=True,exist_ok=True)
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS people (
                user_id INTEGER PRIMARY KEY, username TEXT NOT NULL DEFAULT '',
                display_name TEXT NOT NULL DEFAULT '', consent INTEGER NOT NULL DEFAULT 0,
                embedding BLOB, photo_path TEXT, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    def _connect(self):
        con=sqlite3.connect(self.db_path); con.row_factory=sqlite3.Row; return con
    def set_consent(self,user_id,username,display_name):
        with self._connect() as con:
            con.execute("""INSERT INTO people(user_id,username,display_name,consent) VALUES(?,?,?,1)
            ON CONFLICT(user_id) DO UPDATE SET username=excluded.username,display_name=excluded.display_name,
            consent=1,updated_at=CURRENT_TIMESTAMP""",(user_id,username,display_name))
    def has_consent(self,user_id):
        with self._connect() as con:
            r=con.execute("SELECT consent FROM people WHERE user_id=?",(user_id,)).fetchone()
            return bool(r and r["consent"])
    def has_photo(self,user_id):
        with self._connect() as con:
            r=con.execute("SELECT embedding FROM people WHERE user_id=? AND consent=1",(user_id,)).fetchone()
            return bool(r and r["embedding"])
    def add_person(self,user_id,embedding,source_path):
        # Keep only the embedding; do not retain the uploaded source photograph.
        try:
            Path(source_path).unlink(missing_ok=True)
        except OSError:
            pass
        vector=np.asarray(embedding,dtype=np.float32)
        with self._connect() as con:
            con.execute("UPDATE people SET embedding=?,photo_path=NULL,updated_at=CURRENT_TIMESTAMP WHERE user_id=? AND consent=1",(vector.tobytes(),user_id))
    def search(self,embedding,exclude_user_id,limit=5,threshold=0.35):
        q=np.asarray(embedding,dtype=np.float32); results=[]
        with self._connect() as con:
            rows=con.execute("SELECT user_id,username,display_name,embedding FROM people WHERE consent=1 AND embedding IS NOT NULL AND user_id!=?",(exclude_user_id,)).fetchall()
        qn=np.linalg.norm(q)
        if qn==0:return []
        for r in rows:
            v=np.frombuffer(r["embedding"],dtype=np.float32)
            if v.shape!=q.shape:continue
            den=qn*np.linalg.norm(v)
            if den==0:continue
            d=float(1.0-np.dot(q,v)/den)
            if d<=threshold:results.append((dict(r),d))
        results.sort(key=lambda x:x[1]); return results[:limit]
    def delete_user(self,user_id):
        with self._connect() as con:
            r=con.execute("SELECT photo_path FROM people WHERE user_id=?",(user_id,)).fetchone()
            if r and r["photo_path"]:
                try:Path(r["photo_path"]).unlink(missing_ok=True)
                except OSError:pass
            con.execute("DELETE FROM people WHERE user_id=?",(user_id,))
    def count(self):
        with self._connect() as con:
            return con.execute("SELECT COUNT(*) FROM people WHERE consent=1 AND embedding IS NOT NULL").fetchone()[0]
