import os
import requests

GRAPH_VERSION = os.getenv("IG_GRAPH_VERSION", "v21.0")

def _auth_params(access_token: str):
    return {"access_token": access_token}

def hide_comment(comment_id: str, access_token: str) -> dict:
    """
    Hide an Instagram comment you own using the Graph API.
    Requires instagram_manage_comments permission.
    """
    url = f"https://graph.facebook.com/{GRAPH_VERSION}/{comment_id}"
    params = {"hide": "true", **_auth_params(access_token)}
    r = requests.post(url, params=params, timeout=15)
    return {"ok": r.ok, "status_code": r.status_code, "text": r.text}

def unhide_comment(comment_id: str, access_token: str) -> dict:
    url = f"https://graph.facebook.com/{GRAPH_VERSION}/{comment_id}"
    params = {"hide": "false", **_auth_params(access_token)}
    r = requests.post(url, params=params, timeout=15)
    return {"ok": r.ok, "status_code": r.status_code, "text": r.text}

def delete_comment(comment_id: str, access_token: str) -> dict:
    """
    Delete an Instagram comment you own using the Graph API.
    Requires instagram_manage_comments permission.
    """
    url = f"https://graph.facebook.com/{GRAPH_VERSION}/{comment_id}"
    params = _auth_params(access_token)
    r = requests.delete(url, params=params, timeout=15)
    return {"ok": r.ok, "status_code": r.status_code, "text": r.text}

def list_media_comments(media_id: str, access_token: str, limit: int = 25) -> dict:
    """
    List comments for a media post.
    """
    url = f"https://graph.facebook.com/{GRAPH_VERSION}/{media_id}/comments"
    params = {"fields": "id,text,username,timestamp,hidden", "limit": limit, **_auth_params(access_token)}
    r = requests.get(url, params=params, timeout=15)
    return {"ok": r.ok, "status_code": r.status_code, "json": r.json() if r.ok else None, "text": r.text}