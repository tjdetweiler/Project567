"""Password protection for the public pages' data.

The pages are public, so the data they show is encrypted (AES-256-GCM, key from PBKDF2-SHA256) with the password in the
PAGE_PASSWORD secret. The browser asks for the password and decrypts the data on your device. Without a password
the files are written as plain JSON (and a warning is printed)."""
import base64, hashlib, json, os

ITER = 200_000


def b64(x):
    return base64.b64encode(x).decode()


def encrypt(obj, password):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, iv = os.urandom(16), os.urandom(12)
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITER, 32)
    ct = AESGCM(key).encrypt(iv, json.dumps(obj, separators=(",", ":")).encode(), None)     # ciphertext followed by the 16-byte tag
    return {"v": 1, "iter": ITER, "salt": b64(salt), "iv": b64(iv), "ct": b64(ct)}


def decrypt(enc, password):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(enc["salt"]), enc["iter"], 32)
    return json.loads(AESGCM(key).decrypt(base64.b64decode(enc["iv"]), base64.b64decode(enc["ct"]), None))


def write_public(folder, name, obj):
    """Writes folder/name.enc.json when PAGE_PASSWORD is set (and removes the plain file), otherwise folder/name.json."""
    os.makedirs(folder, exist_ok=True)
    plain, enc = os.path.join(folder, name + ".json"), os.path.join(folder, name + ".enc.json")
    pw = os.environ.get("PAGE_PASSWORD")
    if pw:
        json.dump(encrypt(obj, pw), open(enc, "w"), separators=(",", ":"))
        if os.path.exists(plain):
            os.remove(plain)
        return enc
    print(f"WARNING: PAGE_PASSWORD is not set, so {plain} is public and readable by anyone")
    json.dump(obj, open(plain, "w"), separators=(",", ":"))
    if os.path.exists(enc):
        os.remove(enc)
    return plain
