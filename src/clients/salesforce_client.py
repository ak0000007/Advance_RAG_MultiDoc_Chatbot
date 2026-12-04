"""
Async Salesforce Client for JWT Bearer Flow and Apex API calls.
Follows SOLID principles: injected with configuration, independent of global state.
"""

import asyncio
import time
import json
import re
import jwt
import httpx
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

# Default timeout for all Salesforce API calls.
# Prevents hung requests from blocking the graph node indefinitely.
_TIMEOUT = httpx.Timeout(10.0)

# Connection pool limits for persistent client: keeps connections alive, caps total sockets
_DEFAULT_LIMITS = httpx.Limits(
    max_keepalive_connections=20,
    max_connections=50,
    keepalive_expiry=30.0,
)

# Cache tokens for 4 minutes (JWT exp is 5 min). Leaves 60s safety margin.
_TOKEN_TTL = 240

# Apex REST classes call JSON.serialize() which produces a JSON *string* body.
# resp.json() then decodes the outer envelope, returning a Python str.
# This helper unwraps that second layer when present.
_SF_ID_RE = re.compile(r'^[a-zA-Z0-9]{15}([a-zA-Z0-9]{3})?$')
_SF_API_VERSION_RE = re.compile(r'^v\d{2,3}\.\d$')
_ALLOWED_SOBJECTS = frozenset({
    "Booking__c",
    "Travel_Booking__c",
    "Travel_Package__c",
    "Payment__c",
    "Opportunity",
    "Account",
    "Contact",
})

# Security Allowlist for direct Invocable Actions REST API (/actions/custom/apex|flow/...).
# Internal helper invocables (NotificationService, FlightSearchController, *Serializer,
# MessagingEndUserContactResolver) are intentionally excluded.
_ALLOWED_APEX_ACTIONS = frozenset({
    "AgentSearchTripsAction",
    "AgentQuoteTripAction",
    "AgentFlightSearchAction",
    "AgentHotelSearchAction",
    "AgentCreateBookingAction",
    "AgentAddHotelAction",
    "AgentCreatePaymentLinkAction",
    "AgentSendNotificationAction",
    "AgentGetBookingAction",
    "AgentItineraryAction",
    "AgentDocumentsAction",
    "AgentVisaStatusAction",
    "AgentCancellationPreviewAction",
    "AgentCancelBookingAction",
    "AgentRefundStatusAction",
    "AgentReviewSubmitAction",
    "AgentCreateCaseAction",
    "ItineraryPromptService",
    "ItineraryService",
})

_ALLOWED_FLOW_ACTIONS: frozenset[str] = frozenset()


def _parse_invocable_response(resp: httpx.Response) -> dict[str, Any]:
    """
    Unwrap Salesforce's two-layer Invocable Action REST response:
      Layer 1 (Salesforce platform): [{"actionName", "isSuccess", "errors", "outputValues"}]
      Layer 2 (AgentActionSupport DTO): outputValues = {"success": bool, "message": str, "data": json_str}
    Normalizes into uniform client dict: {isSuccess, statusCode, message, data, rawOutput}.
    """
    status = getattr(resp, "status_code", 500)
    try:
        body = resp.json()
    except (json.JSONDecodeError, ValueError):
        text = getattr(resp, "text", "")
        return {
            "isSuccess": False,
            "statusCode": status,
            "message": text[:500] if text else f"HTTP {status} non-JSON response",
            "data": None,
        }

    if status >= 400:
        if isinstance(body, list) and body and isinstance(body[0], dict):
            msg = "; ".join(str(e.get("message") or e.get("errorCode") or e) for e in body)
            code = body[0].get("errorCode")
        elif isinstance(body, dict):
            msg = str(body.get("message") or body)
            code = body.get("errorCode")
        else:
            msg, code = str(body)[:500], None
        return {
            "isSuccess": False,
            "statusCode": status,
            "errorCode": code,
            "message": msg or f"HTTP {status} Salesforce error",
            "data": None,
        }

    item = body[0] if isinstance(body, list) and body else (body if isinstance(body, dict) else {})
    if not item.get("isSuccess", False):
        errs = item.get("errors") or []
        err_msg = "; ".join(
            str(e.get("message") or e.get("statusCode") or e) if isinstance(e, dict) else str(e)
            for e in errs
        )
        return {
            "isSuccess": False,
            "statusCode": status,
            "message": err_msg or "Salesforce Invocable Action execution failed.",
            "data": None,
        }

    outputs = item.get("outputValues") or {}
    biz_ok = outputs.get("success")
    if biz_ok is None:
        # Utility invocables / Flows that omit a boolean 'success' output field
        biz_ok = True

    raw_data = outputs.get("data")
    parsed_data = raw_data
    if isinstance(raw_data, str) and raw_data.strip():
        try:
            parsed_data = json.loads(raw_data)
        except (json.JSONDecodeError, ValueError):
            parsed_data = raw_data

    return {
        "isSuccess": bool(biz_ok),
        "statusCode": status,
        "message": str(outputs.get("message") or ""),
        "data": parsed_data,
        "rawOutput": outputs,
    }


def _parse_api_response(resp: httpx.Response) -> dict[str, Any]:
    status = getattr(resp, "status_code", 500)
    try:
        raw = resp.json()
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                return {"isSuccess": False, "success": False, "statusCode": status, "message": raw, "data": None}
        if isinstance(raw, list):
            messages = []
            first_code = None
            for item in raw:
                if isinstance(item, dict):
                    if first_code is None and item.get("errorCode"):
                        first_code = item.get("errorCode")
                    messages.append(str(item.get("message") or item.get("errorCode") or item))
                else:
                    messages.append(str(item))
            return {
                "isSuccess": False,
                "success": False,
                "statusCode": status,
                "message": "; ".join(messages) if messages else f"HTTP {status} Salesforce error",
                "errorCode": first_code,
                "data": None,
            }
        if isinstance(raw, dict):
            if status >= 400 and "isSuccess" not in raw:
                raw = {
                    **raw,
                    "isSuccess": False,
                    "success": raw.get("success", False),
                    "statusCode": raw.get("statusCode", status),
                }
            return raw
        return {
            "isSuccess": False,
            "success": False,
            "statusCode": status,
            "message": str(raw),
            "data": None,
        }
    except (json.JSONDecodeError, ValueError):
        text = getattr(resp, "text", "")
        return {
            "isSuccess": False,
            "success": False,
            "statusCode": status,
            "message": text[:500] if text else f"HTTP {status} non-JSON response",
            "data": None,
        }


class SalesforceAsyncClient:
    def __init__(
        self,
        client_id: str,
        login_url: str,
        private_key_path: Optional[str] = None,
        domain: str = "",
        http_client: Optional[httpx.AsyncClient] = None,
    ):
        self.client_id = client_id
        self.login_url = login_url.rstrip("/")
        self.domain = domain.rstrip("/")
        self.private_key_path = Path(private_key_path) if private_key_path else None

        self._private_key = self._load_private_key() if self.private_key_path is not None else None
        # {username: (token, expiry_timestamp)}
        self._token_cache: dict[str, tuple[str, float]] = {}
        self._lock = asyncio.Lock()
        self._username_locks: dict[str, asyncio.Lock] = {}
        self._client = http_client
        self._owns_client = http_client is None

    @property
    def http_client(self) -> httpx.AsyncClient:
        """Return active connection-pooled AsyncClient or instantiate on demand."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=_TIMEOUT, limits=_DEFAULT_LIMITS)
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        """Close persistent HTTP client and release connection pool sockets."""
        if self._owns_client and self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self) -> "SalesforceAsyncClient":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.aclose()

    def _load_private_key(self) -> str:
        if self.private_key_path is None or not self.private_key_path.exists():
            raise FileNotFoundError(f"Salesforce private key not found at {self.private_key_path}")
        with open(self.private_key_path, "r") as f:
            return f.read()

    async def _request_with_retry(self, method: str, url: str, **kwargs) -> httpx.Response:
        """Execute HTTP request with backoff for rate limits (429) and gateway errors (502, 503, 504)."""
        max_retries = 3
        base_delay = 0.5
        for attempt in range(max_retries):
            try:
                fn = getattr(self.http_client, method.lower())
                resp = await fn(url, **kwargs)
                if resp.status_code in (429, 502, 503, 504) and attempt < max_retries - 1:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else base_delay * (2 ** attempt)
                    await asyncio.sleep(min(delay, 2.0))
                    continue
                return resp
            except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError):
                if attempt < max_retries - 1:
                    await asyncio.sleep(base_delay * (2 ** attempt))
                    continue
                raise
        return await getattr(self.http_client, method.lower())(url, **kwargs)

    async def _get_user_lock(self, username: str) -> asyncio.Lock:
        async with self._lock:
            lock = self._username_locks.get(username)
            if lock is None:
                lock = asyncio.Lock()
                self._username_locks[username] = lock
            return lock

    async def get_access_token(self, username: str, force_refresh: bool = False) -> str:
        """
        Exchange JWT for a Salesforce Access Token scoped to the user.
        Caches tokens in memory for _TOKEN_TTL seconds using per-username locks
        so concurrent users never serialize behind a single global lock.
        """
        if self._private_key is None:
            raise RuntimeError(
                "JWT Bearer private key is not configured; delegated OAuth access_token is required."
            )
        user_lock = await self._get_user_lock(username)
        async with user_lock:
            now = time.time()
            if not force_refresh:
                cached = self._token_cache.get(username)
                if cached and cached[1] > now:
                    return cached[0]

            payload = {
                "iss": self.client_id,
                "aud": self.login_url,
                "sub": username,
                "exp": int(now) + 300,
            }

            encoded_jwt = jwt.encode(payload, self._private_key, algorithm="RS256")

            resp = await self._request_with_retry(
                "post",
                f"{self.login_url}/services/oauth2/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                    "assertion": encoded_jwt,
                },
            )
            resp.raise_for_status()
            try:
                token = resp.json()["access_token"]
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                raise RuntimeError(f"Failed to parse Salesforce access token: {resp.text[:200]}") from e

            self._token_cache[username] = (token, now + _TOKEN_TTL)
            return token

    def _resolve_base_url(self, instance_url: Optional[str] = None) -> str:
        return (instance_url or self.domain).rstrip("/")

    async def _authed_request(
        self,
        method: str,
        url: str,
        username: str,
        extra_headers: Optional[dict[str, str]] = None,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
        **kwargs,
    ) -> httpx.Response:
        """
        Execute an authenticated SF request.
        - Delegated OAuth mode (access_token provided): sends Bearer token directly; on 401 calls refresh_cb once.
          Never falls back to JWT Bearer impersonation.
        - Legacy JWT Bearer mode: fetches token via get_access_token(username); on 401 evicts cache & retries once.
        """
        if access_token is not None:
            token = access_token
            headers = {"Authorization": f"Bearer {token}", **(extra_headers or {})}
            resp = await self._request_with_retry(method, url, headers=headers, **kwargs)
            if resp.status_code == 401 and refresh_cb is not None:
                token = await refresh_cb()
                headers = {"Authorization": f"Bearer {token}", **(extra_headers or {})}
                resp = await self._request_with_retry(method, url, headers=headers, **kwargs)
            return resp

        token = await self.get_access_token(username)
        headers = {"Authorization": f"Bearer {token}", **(extra_headers or {})}
        resp = await self._request_with_retry(method, url, headers=headers, **kwargs)
        if resp.status_code == 401:
            self._token_cache.pop(username, None)
            token = await self.get_access_token(username, force_refresh=True)
            headers = {"Authorization": f"Bearer {token}", **(extra_headers or {})}
            resp = await self._request_with_retry(method, url, headers=headers, **kwargs)
        return resp

    async def get_opportunities(
        self,
        username: str,
        search: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """
        Call the custom Apex REST API: GET /services/apexrest/AgentOpportunities
        """
        base = self._resolve_base_url(instance_url)
        url = f"{base}/services/apexrest/AgentOpportunities"
        params = {"search": search} if search else {}

        resp = await self._authed_request(
            "get",
            url,
            username,
            params=params,
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
        )
        if resp.status_code >= 500:
            resp.raise_for_status()
        return _parse_api_response(resp)

    async def update_opportunity_status(
        self,
        username: str,
        opportunity_id: str,
        new_status: str,
        idempotency_key: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """
        Call the custom Apex REST API: PATCH /services/apexrest/Opportunity/StatusUpdate/
        Returns the structured JSON from OpportunityStatusAPI.cls.
        Raises on HTTP 5xx; passes 4xx back as structured errors for the caller to handle.
        """
        base = self._resolve_base_url(instance_url)
        url = f"{base}/services/apexrest/Opportunity/StatusUpdate/"
        payload = {
            "opportunityId": opportunity_id,
            "newStatus": new_status,
        }
        extra_headers = {"Content-Type": "application/json"}
        if idempotency_key:
            extra_headers["Idempotency-Key"] = idempotency_key

        resp = await self._authed_request(
            "patch",
            url,
            username,
            extra_headers=extra_headers,
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
            json=payload,
        )
        if resp.status_code >= 500:
            resp.raise_for_status()

        return _parse_api_response(resp)

    # ── Internal helper ──────────────────────────────────────────────────────

    async def _resolve_id_by_name(
        self,
        token: str,
        sobject: str,
        name: str,
        instance_url: Optional[str] = None,
    ) -> Optional[str]:
        """SOQL lookup: record Name → Salesforce Id."""
        if sobject not in _ALLOWED_SOBJECTS:
            raise ValueError(f"Invalid sobject for query resolution: '{sobject}'")
        clean_name = re.sub(r'[\x00-\x1f\x7f]', '', name).strip()[:255]
        safe_name = clean_name.replace('\\', '\\\\').replace("'", "\\'")
        base = self._resolve_base_url(instance_url)
        url = f"{base}/services/data/v60.0/query"
        resp = await self._request_with_retry(
            "get",
            url,
            headers={"Authorization": f"Bearer {token}"},
            params={"q": f"SELECT Id FROM {sobject} WHERE Name = '{safe_name}' LIMIT 1"},
        )
        if resp.status_code != 200:
            return None
        data = _parse_api_response(resp)
        if isinstance(data, dict):
            records = data.get("records", [])
            return records[0]["Id"] if records else None
        return None

    async def _resolve_id_by_name_authed(
        self,
        username: str,
        sobject: str,
        name: str,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> Optional[str]:
        if access_token is not None:
            resolved = await self._resolve_id_by_name(access_token, sobject, name, instance_url=instance_url)
            if resolved is None and refresh_cb is not None:
                fresh = await refresh_cb()
                resolved = await self._resolve_id_by_name(fresh, sobject, name, instance_url=instance_url)
            return resolved
        token = await self.get_access_token(username)
        return await self._resolve_id_by_name(token, sobject, name, instance_url=instance_url)

    # ── Booking APIs ─────────────────────────────────────────────────────────

    async def get_booking(
        self,
        username: str,
        booking_id_or_name: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """GET /services/apexrest/Agent/Booking/Get/ — single by ID/name or all user bookings."""
        params: dict[str, str] = {}
        if booking_id_or_name and booking_id_or_name.strip():
            booking_id = booking_id_or_name.strip()
            if not _SF_ID_RE.match(booking_id):
                resolved = await self._resolve_id_by_name_authed(
                    username,
                    "Booking__c",
                    booking_id,
                    access_token=access_token,
                    instance_url=instance_url,
                    refresh_cb=refresh_cb,
                )
                if not resolved:
                    return {"isSuccess": False, "message": f"No booking found with name '{booking_id}'.", "data": None}
                booking_id = resolved
            params["bookingId"] = booking_id

        base = self._resolve_base_url(instance_url)
        resp = await self._authed_request(
            "get",
            f"{base}/services/apexrest/Agent/Booking/Get/",
            username,
            params=params,
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
        )
        if resp.status_code >= 500:
            resp.raise_for_status()
        return _parse_api_response(resp)

    async def update_booking(
        self,
        username: str,
        booking_id: str,
        update_fields: dict[str, Any],
        idempotency_key: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """PATCH /services/apexrest/Agent/Booking/Update/"""
        payload = {"bookingId": booking_id, **update_fields}
        extra_headers = {"Content-Type": "application/json"}
        if idempotency_key:
            extra_headers["Idempotency-Key"] = idempotency_key

        base = self._resolve_base_url(instance_url)
        resp = await self._authed_request(
            "patch",
            f"{base}/services/apexrest/Agent/Booking/Update/",
            username,
            extra_headers=extra_headers,
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
            json=payload,
        )
        if resp.status_code >= 500:
            resp.raise_for_status()
        return _parse_api_response(resp)

    # ── Travel Package APIs ──────────────────────────────────────────────────

    async def get_travel_packages(
        self,
        username: str,
        package_id: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """GET /services/apexrest/Agent/TravelPackage/Get/ — single by ID/name or all active."""
        params: dict[str, str] = {}
        if package_id and package_id.strip():
            pid = package_id.strip()
            if not _SF_ID_RE.match(pid):
                resolved = await self._resolve_id_by_name_authed(
                    username,
                    "Travel_Package__c",
                    pid,
                    access_token=access_token,
                    instance_url=instance_url,
                    refresh_cb=refresh_cb,
                )
                if not resolved:
                    return {"isSuccess": False, "message": f"No travel package found with name '{pid}'.", "data": None}
                pid = resolved
            params["packageId"] = pid

        base = self._resolve_base_url(instance_url)
        resp = await self._authed_request(
            "get",
            f"{base}/services/apexrest/Agent/TravelPackage/Get/",
            username,
            params=params,
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
        )
        if resp.status_code >= 500:
            resp.raise_for_status()
        return _parse_api_response(resp)

    async def update_travel_package(
        self,
        username: str,
        package_id: str,
        update_fields: dict[str, Any],
        idempotency_key: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """PATCH /services/apexrest/Agent/TravelPackage/Update/"""
        payload = {"packageId": package_id, **update_fields}
        extra_headers = {"Content-Type": "application/json"}
        if idempotency_key:
            extra_headers["Idempotency-Key"] = idempotency_key

        base = self._resolve_base_url(instance_url)
        resp = await self._authed_request(
            "patch",
            f"{base}/services/apexrest/Agent/TravelPackage/Update/",
            username,
            extra_headers=extra_headers,
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
            json=payload,
        )
        if resp.status_code >= 500:
            resp.raise_for_status()
        return _parse_api_response(resp)

    # ── Payment APIs ─────────────────────────────────────────────────────────

    async def get_payments(
        self,
        username: str,
        booking_id: Optional[str] = None,
        payment_id: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """GET /services/apexrest/Agent/Payment/Get/ — by paymentId/name, bookingId/name, or all user payments."""
        params: dict[str, str] = {}

        if payment_id and payment_id.strip():
            pid = payment_id.strip()
            if not _SF_ID_RE.match(pid):
                resolved = await self._resolve_id_by_name_authed(
                    username,
                    "Payment__c",
                    pid,
                    access_token=access_token,
                    instance_url=instance_url,
                    refresh_cb=refresh_cb,
                )
                if not resolved:
                    return {"isSuccess": False, "message": f"No payment found with name '{pid}'.", "data": None}
                pid = resolved
            params["paymentId"] = pid
        elif booking_id and booking_id.strip():
            bid = booking_id.strip()
            if not _SF_ID_RE.match(bid):
                resolved = await self._resolve_id_by_name_authed(
                    username,
                    "Booking__c",
                    bid,
                    access_token=access_token,
                    instance_url=instance_url,
                    refresh_cb=refresh_cb,
                )
                if not resolved:
                    return {"isSuccess": False, "message": f"No booking found with name '{bid}'.", "data": None}
                bid = resolved
            params["bookingId"] = bid

        base = self._resolve_base_url(instance_url)
        resp = await self._authed_request(
            "get",
            f"{base}/services/apexrest/Agent/Payment/Get/",
            username,
            params=params,
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
        )
        if resp.status_code >= 500:
            resp.raise_for_status()
        return _parse_api_response(resp)

    async def update_payment(
        self,
        username: str,
        payment_id: str,
        update_fields: dict[str, Any],
        idempotency_key: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """PATCH /services/apexrest/Agent/Payment/Update/"""
        payload = {"paymentId": payment_id, **update_fields}
        extra_headers = {"Content-Type": "application/json"}
        if idempotency_key:
            extra_headers["Idempotency-Key"] = idempotency_key

        base = self._resolve_base_url(instance_url)
        resp = await self._authed_request(
            "patch",
            f"{base}/services/apexrest/Agent/Payment/Update/",
            username,
            extra_headers=extra_headers,
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
            json=payload,
        )
        if resp.status_code >= 500:
            resp.raise_for_status()
        return _parse_api_response(resp)

    async def check_user_record_access(
        self,
        user_id: str,
        record_ids: list[str],
        auth_username: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, bool]:
        """
        Query Salesforce UserRecordAccess to determine read permissions on a list of record IDs.
        Returns a mapping: record_id -> has_read_access (bool).
        """
        if not record_ids or not user_id:
            return {}

        safe_ids = [
            clean
            for rid in record_ids
            if rid and (clean := re.sub(r'[^a-zA-Z0-9]', '', str(rid)))
        ]
        safe_user_id = re.sub(r'[^a-zA-Z0-9]', '', str(user_id))
        if not safe_ids or not safe_user_id:
            return {}

        formatted_ids = ",".join(f"'{rid}'" for rid in safe_ids)
        soql = f"SELECT RecordId, HasReadAccess FROM UserRecordAccess WHERE UserId = '{safe_user_id}' AND RecordId IN ({formatted_ids})"

        uname = auth_username or user_id
        base = self._resolve_base_url(instance_url)
        url = f"{base}/services/data/v60.0/query/"
        resp = await self._authed_request(
            "get",
            url,
            uname,
            extra_headers={"Content-Type": "application/json"},
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
            params={"q": soql},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Salesforce UserRecordAccess query failed HTTP {resp.status_code}: {resp.text}")

        data = resp.json()
        records = data.get("records", []) if isinstance(data, dict) else []
        result = {rid: False for rid in safe_ids}
        for r in records:
            if "RecordId" in r:
                result[r["RecordId"]] = bool(r.get("HasReadAccess", False))
        return result

    # ── Direct Invocable Actions (Apex @InvocableMethod + Autolaunched Flows) ──

    def _validate_invocable_target(self, action_name: str, action_kind: str, api_version: str) -> None:
        if action_kind not in ("apex", "flow"):
            raise ValueError(f"Unsupported invocable action_kind: '{action_kind}'.")
        if not _SF_API_VERSION_RE.match(api_version):
            raise ValueError(f"Invalid Salesforce API version: '{api_version}'.")
        allowed = _ALLOWED_APEX_ACTIONS if action_kind == "apex" else _ALLOWED_FLOW_ACTIONS
        if action_name not in allowed:
            raise ValueError(f"Salesforce {action_kind} action '{action_name}' is not in the security allowlist.")

    async def invoke_salesforce_action(
        self,
        username: str,
        action_name: str,
        inputs: dict[str, Any],
        *,
        action_kind: str = "apex",
        api_version: str = "v63.0",
        timeout_seconds: Optional[float] = None,
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """
        Invoke an allowlisted Salesforce @InvocableMethod Apex class or active Autolaunched Flow
        directly via /services/data/{api_version}/actions/custom/{apex|flow}/{action_name}
        (1x LLM cost — bypasses Agentforce Agent API).
        """
        self._validate_invocable_target(action_name, action_kind, api_version)
        clean_inputs = {k: v for k, v in (inputs or {}).items() if v is not None and v != ""}
        base = self._resolve_base_url(instance_url)
        url = f"{base}/services/data/{api_version}/actions/custom/{action_kind}/{action_name}"
        kwargs: dict[str, Any] = {
            "extra_headers": {"Content-Type": "application/json"},
            "json": {"inputs": [clean_inputs]},
            "access_token": access_token,
            "instance_url": instance_url,
            "refresh_cb": refresh_cb,
        }
        if timeout_seconds is not None:
            kwargs["timeout"] = httpx.Timeout(timeout_seconds)

        resp = await self._authed_request("post", url, username, **kwargs)
        if resp.status_code >= 500:
            resp.raise_for_status()
        return _parse_invocable_response(resp)

    async def describe_invocable_action(
        self,
        username: str,
        action_name: str,
        *,
        action_kind: str = "apex",
        api_version: str = "v63.0",
        access_token: Optional[str] = None,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> dict[str, Any]:
        """GET /services/data/{api_version}/actions/custom/{apex|flow}/{action_name} metadata."""
        self._validate_invocable_target(action_name, action_kind, api_version)
        base = self._resolve_base_url(instance_url)
        url = f"{base}/services/data/{api_version}/actions/custom/{action_kind}/{action_name}"
        resp = await self._authed_request(
            "get",
            url,
            username,
            access_token=access_token,
            instance_url=instance_url,
            refresh_cb=refresh_cb,
        )
        resp.raise_for_status()
        return resp.json()


class DelegatedSalesforceCredentials:
    """
    In-memory per-request holder for delegated OAuth credentials.
    Non-primitive type stored under '__'-prefixed configurable key so LangGraph's
    get_checkpoint_metadata() never persists tokens into checkpoints or traces.
    """

    __slots__ = ("access_token", "instance_url", "refresh_cb")

    def __init__(
        self,
        access_token: str,
        instance_url: Optional[str] = None,
        refresh_cb: Optional[Callable[[], Awaitable[str]]] = None,
    ) -> None:
        self.access_token = access_token
        self.instance_url = instance_url
        self.refresh_cb = refresh_cb

    def __repr__(self) -> str:
        return "<DelegatedSalesforceCredentials [REDACTED]>"


def extract_delegated_sf_kwargs(config: Optional[Any]) -> dict[str, Any]:
    """
    Extract delegated OAuth kwargs (access_token, instance_url, refresh_cb) from
    RunnableConfig['configurable'] ONLY when delegated credentials are present.
    Returns empty dict in legacy/mock modes so strict mock signatures stay intact.
    """
    cfg = (config or {}).get("configurable", {}) if isinstance(config, dict) else (getattr(config, "configurable", {}) or {})
    delegated = cfg.get("__sf_delegated__")
    if isinstance(delegated, DelegatedSalesforceCredentials) and delegated.access_token:
        kwargs: dict[str, Any] = {"access_token": delegated.access_token}
        if delegated.instance_url:
            kwargs["instance_url"] = delegated.instance_url
        if delegated.refresh_cb is not None:
            kwargs["refresh_cb"] = delegated.refresh_cb
        return kwargs

    access_token = cfg.get("sf_access_token")
    if not access_token:
        return {}
    kwargs = {"access_token": access_token}
    if cfg.get("sf_instance_url"):
        kwargs["instance_url"] = cfg["sf_instance_url"]
    if cfg.get("sf_refresh_cb") is not None:
        kwargs["refresh_cb"] = cfg["sf_refresh_cb"]
    return kwargs
