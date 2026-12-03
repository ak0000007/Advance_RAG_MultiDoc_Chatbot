"""
Declarative Registry of Direct Salesforce Invocable Actions (Apex @InvocableMethod & Autolaunched Flows).

All 17 core Sahay actions + 2 itinerary authoring invocables from `Travel Project` are mapped
here with strict Pydantic schemas. Sensitive fields (`verifiedContactId`, `confirm*`,
`idempotencyKey`) are intentionally omitted from LLM schemas and injected server-side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Type
from pydantic import BaseModel, Field


# ── Pydantic Input Schemas (LLM-visible arguments only) ───────────────────────


class SearchTripsInput(BaseModel):
    destinationName: Optional[str] = Field(
        None, description="Destination name or partial name (e.g. 'Kyoto', 'Japan'). Leave blank to list all."
    )
    startDate: Optional[str] = Field(None, description="Earliest departure date (YYYY-MM-DD).")
    endDate: Optional[str] = Field(None, description="Latest departure date (YYYY-MM-DD).")
    travellers: Optional[int] = Field(1, ge=1, le=20, description="Number of travellers requiring seats.")
    maxResults: Optional[int] = Field(5, ge=1, le=10, description="Max departures to return (1-10).")


class QuoteTripInput(BaseModel):
    departureId: str = Field(..., description="18-char Salesforce Departure__c ID returned by sf_search_trips.")
    travellers: Optional[int] = Field(1, ge=1, le=20, description="Number of travellers.")
    currencyCode: Optional[str] = Field(
        None, description="Optional ISO currency code (e.g. 'EUR', 'USD') for indicative conversion."
    )


class FlightSearchInput(BaseModel):
    origin: str = Field(..., min_length=3, max_length=3, description="3-letter IATA origin airport code (e.g. 'DEL', 'JFK').")
    destination: str = Field(..., min_length=3, max_length=3, description="3-letter IATA destination airport code (e.g. 'KIX', 'LHR').")
    departureDate: str = Field(..., description="Anchor departure date (YYYY-MM-DD).")
    flexibilityDays: Optional[int] = Field(0, ge=0, le=7, description="+/- days around departureDate (0-7).")
    passengers: Optional[int] = Field(1, ge=1, le=9, description="Passenger count.")
    cabinClass: Optional[str] = Field("Economy", description="'Economy', 'Premium Economy', 'Business', or 'First'.")
    tripType: Optional[str] = Field("One-way", description="'One-way' or 'Round trip'.")


class HotelSearchInput(BaseModel):
    destination: Optional[str] = Field(None, description="City, country, or hotel name.")
    checkIn: str = Field(..., description="Check-in date (YYYY-MM-DD).")
    checkOut: str = Field(..., description="Check-out date (YYYY-MM-DD).")
    rooms: Optional[int] = Field(1, ge=1, le=10, description="Number of rooms (1-10).")


class CreateBookingInput(BaseModel):
    departureId: str = Field(..., description="18-char Departure__c ID returned by sf_search_trips.")
    travellerNames: str = Field(..., description="Semicolon-separated full names, e.g. 'Priya Sharma; Aarav Sharma'.")
    contactEmail: Optional[str] = Field(None, description="Traveller Contact email (employee mode).")
    contactId: Optional[str] = Field(None, description="18-char Salesforce Contact ID if already known.")
    currencyCode: Optional[str] = Field(None, description="Org ISO currency code; leave blank for default.")
    specialRequests: Optional[str] = Field(None, description="Meal, accessibility, or seating notes.")
    opportunityId: Optional[str] = Field(None, description="Optional Opportunity ID to link.")
    # confirmBooking, verifiedContactId, idempotencyKey -> injected server-side ONLY.


class AddHotelInput(BaseModel):
    bookingReference: str = Field(..., description="Booking number (e.g. 'BK-000042') or Salesforce Booking ID.")
    hotelId: str = Field(..., description="Hotel Account ID returned by sf_search_hotels.")
    checkIn: str = Field(..., description="Check-in date (YYYY-MM-DD) within trip dates.")
    checkOut: str = Field(..., description="Check-out date (YYYY-MM-DD) within trip dates.")
    rooms: Optional[int] = Field(1, ge=1, le=10, description="Number of rooms (1-10).")
    # confirmAdd, verifiedContactId -> injected server-side ONLY.


class AuthorizePaymentInput(BaseModel):
    bookingReference: str = Field(..., description="Booking number (e.g. 'BK-000042') or Salesforce Booking ID.")
    # confirmPaymentRequest, verifiedContactId -> injected server-side ONLY.


class SendNotificationInput(BaseModel):
    bookingReference: str = Field(..., description="Booking number (e.g. 'BK-000042') or Salesforce Booking ID.")
    templateName: Optional[str] = Field(
        "BOOKING_CONFIRMED",
        description="One of: BOOKING_CONFIRMED, DEPARTURE_REMINDER, VISA_REMINDER, REFUND_SETTLED.",
    )
    channel: Optional[str] = Field("Email", description="Notification channel (default 'Email').")
    # verifiedContactId -> injected server-side ONLY.


class BookingReferenceInput(BaseModel):
    bookingReference: str = Field(..., description="Booking number (e.g. 'BK-000042') or 18-char Salesforce Booking ID.")
    # verifiedContactId -> injected server-side ONLY.


class GetItineraryInput(BaseModel):
    bookingReference: str = Field(..., description="Booking number (e.g. 'BK-000042') or Salesforce Booking ID.")
    dayNumber: Optional[int] = Field(None, ge=1, le=30, description="Optional 1-based day number; leave blank for full plan.")


class CancelBookingInput(BaseModel):
    bookingReference: str = Field(..., description="Booking number (e.g. 'BK-000042') or Salesforce Booking ID.")
    reason: str = Field(..., description="Traveller's reason for cancelling.")
    cancellationType: Optional[str] = Field("Full Cancellation", description="'Full Cancellation' or 'Partial Cancellation'.")
    emergency: Optional[bool] = Field(False, description="True only for medical or emergency cancellations.")
    # confirmCancellation, verifiedContactId -> injected server-side ONLY.


class SubmitReviewInput(BaseModel):
    bookingReference: str = Field(..., description="Completed booking number (e.g. 'BK-000042') or Salesforce Booking ID.")
    rating: float = Field(..., ge=1.0, le=5.0, description="Overall rating from 1 to 5.")
    reviewText: Optional[str] = Field(None, description="Traveller's review comments.")
    hotelRating: Optional[float] = Field(None, ge=1.0, le=5.0, description="Optional hotel rating (1-5).")
    flightRating: Optional[float] = Field(None, ge=1.0, le=5.0, description="Optional flight rating (1-5).")
    valueRating: Optional[float] = Field(None, ge=1.0, le=5.0, description="Optional value rating (1-5).")
    # confirmSubmit, verifiedContactId -> injected server-side ONLY.


class CreateSupportCaseInput(BaseModel):
    bookingReference: str = Field(..., description="Booking number (e.g. 'BK-000042') or Salesforce Booking ID.")
    category: Optional[str] = Field(
        "General Query",
        description="One of: Flight Issue, Hotel Issue, Payment Issue, Visa Issue, Itinerary Change, Cancellation, General Query.",
    )
    subject: Optional[str] = Field(None, description="Short Case subject.")
    description: str = Field(..., description="Full summary of the traveller issue or escalation context.")
    # verifiedContactId -> injected server-side ONLY.


class BuildItineraryPromptInput(BaseModel):
    bookingId: str = Field(..., description="18-char Salesforce Booking__c ID.")


class SaveItineraryJsonInput(BaseModel):
    bookingId: str = Field(..., description="18-char Salesforce Booking__c ID.")
    llmResponse: str = Field(..., description="Day-by-day JSON plan matching ItineraryService schema.")
    replaceExisting: Optional[bool] = Field(False, description="True to replace existing itinerary.")
    regenerateDayNumber: Optional[int] = Field(None, ge=1, le=30, description="Optional single day number to regenerate.")
    promptVersion: Optional[str] = Field(None, description="Prompt version returned by sf_build_itinerary_prompt.")
    modelId: Optional[str] = Field(None, description="Model ID used to generate the itinerary JSON.")


# ── Action Specification & Curated Registry ───────────────────────────────────


@dataclass(frozen=True)
class SalesforceInvocableSpec:
    tool_name: str
    action_name: str
    action_kind: Literal["apex", "flow"]
    description: str
    args_schema: Type[BaseModel]
    domain: Literal["discover", "flights_stays", "booking_ops", "my_trip", "cancel_refund", "support"]
    mode: Literal["read", "write"]
    confirm_param: Optional[str] = None
    supports_idempotency_key: bool = False
    requires_contact_scope: bool = False
    has_callout: bool = False
    record_ref_field: Optional[str] = None
    strict_sf_id_field: Optional[str] = None
    object_label: str = "booking"


SALESFORCE_INVOCABLE_REGISTRY: tuple[SalesforceInvocableSpec, ...] = (
    # 1. Discover Trips
    SalesforceInvocableSpec(
        tool_name="sf_search_trips",
        action_name="AgentSearchTripsAction",
        action_kind="apex",
        description=(
            "Search bookable travel packages and departures by destination and date window with seat availability. "
            "Call BEFORE sf_quote_trip_price or sf_create_trip_booking."
        ),
        args_schema=SearchTripsInput,
        domain="discover",
        mode="read",
    ),
    SalesforceInvocableSpec(
        tool_name="sf_quote_trip_price",
        action_name="AgentQuoteTripAction",
        action_kind="apex",
        description=(
            "Calculate authoritative price breakdown (base, tax, fee, total) for a departureId, "
            "optionally with indicative currency conversion. Call BEFORE sf_create_trip_booking."
        ),
        args_schema=QuoteTripInput,
        domain="discover",
        mode="read",
    ),
    # 2. Flights & Stays
    SalesforceInvocableSpec(
        tool_name="sf_search_flights",
        action_name="AgentFlightSearchAction",
        action_kind="apex",
        description="Search live flight options between two 3-letter IATA airport codes across a flexible date window.",
        args_schema=FlightSearchInput,
        domain="flights_stays",
        mode="read",
        has_callout=True,
    ),
    SalesforceInvocableSpec(
        tool_name="sf_search_hotels",
        action_name="AgentHotelSearchAction",
        action_kind="apex",
        description="Search hotel options and indicative per-night rates for a destination and stay dates.",
        args_schema=HotelSearchInput,
        domain="flights_stays",
        mode="read",
    ),
    # 3. Book My Trip (Mutating / HITL)
    SalesforceInvocableSpec(
        tool_name="sf_create_trip_booking",
        action_name="AgentCreateBookingAction",
        action_kind="apex",
        description=(
            "Request creation of a Confirmed trip booking for a departureId and semicolon-separated traveller names. "
            "ALWAYS run sf_search_trips and sf_quote_trip_price first. System pauses for human approval."
        ),
        args_schema=CreateBookingInput,
        domain="booking_ops",
        mode="write",
        confirm_param="confirmBooking",
        supports_idempotency_key=True,
        requires_contact_scope=True,
        strict_sf_id_field="departureId",
        object_label="booking",
    ),
    SalesforceInvocableSpec(
        tool_name="sf_add_hotel_stay",
        action_name="AgentAddHotelAction",
        action_kind="apex",
        description=(
            "Request adding a hotel stay (from sf_search_hotels) to an existing booking and recalculating the total. "
            "System pauses for human approval."
        ),
        args_schema=AddHotelInput,
        domain="booking_ops",
        mode="write",
        confirm_param="confirmAdd",
        requires_contact_scope=True,
        record_ref_field="bookingReference",
        object_label="booking",
    ),
    SalesforceInvocableSpec(
        tool_name="sf_authorize_trip_payment",
        action_name="AgentCreatePaymentLinkAction",
        action_kind="apex",
        description=(
            "Request payment gateway authorization for the remaining balance due on a booking. "
            "Never takes card numbers or amounts from chat. System pauses for human approval."
        ),
        args_schema=AuthorizePaymentInput,
        domain="booking_ops",
        mode="write",
        confirm_param="confirmPaymentRequest",
        requires_contact_scope=True,
        has_callout=True,
        record_ref_field="bookingReference",
        object_label="payment",
    ),
    SalesforceInvocableSpec(
        tool_name="sf_send_booking_notification",
        action_name="AgentSendNotificationAction",
        action_kind="apex",
        description=(
            "Send or resend an approved booking notification email (BOOKING_CONFIRMED, DEPARTURE_REMINDER, "
            "VISA_REMINDER, REFUND_SETTLED). System pauses for human approval."
        ),
        args_schema=SendNotificationInput,
        domain="booking_ops",
        mode="write",
        requires_contact_scope=True,
        record_ref_field="bookingReference",
        object_label="booking",
    ),
    # 4. My Trip (Grounded Read Views)
    SalesforceInvocableSpec(
        tool_name="sf_get_booking_details",
        action_name="AgentGetBookingAction",
        action_kind="apex",
        description=(
            "Retrieve grounded single-booking view: status, dates, price breakdown, balance due, travellers, "
            "flights, and hotel stays for a bookingReference."
        ),
        args_schema=BookingReferenceInput,
        domain="my_trip",
        mode="read",
        requires_contact_scope=True,
    ),
    SalesforceInvocableSpec(
        tool_name="sf_get_trip_itinerary",
        action_name="AgentItineraryAction",
        action_kind="apex",
        description="Retrieve stored day-by-day itinerary for a booking, optionally filtered to a single dayNumber.",
        args_schema=GetItineraryInput,
        domain="my_trip",
        mode="read",
        requires_contact_scope=True,
    ),
    SalesforceInvocableSpec(
        tool_name="sf_get_travel_documents",
        action_name="AgentDocumentsAction",
        action_kind="apex",
        description="List travel documents (e-tickets, hotel vouchers, visa copies, invoices) attached to a booking.",
        args_schema=BookingReferenceInput,
        domain="my_trip",
        mode="read",
        requires_contact_scope=True,
    ),
    SalesforceInvocableSpec(
        tool_name="sf_get_visa_status",
        action_name="AgentVisaStatusAction",
        action_kind="apex",
        description="Retrieve visa application status, missing document checklist items, and expiry/decision warnings for a booking.",
        args_schema=BookingReferenceInput,
        domain="my_trip",
        mode="read",
        requires_contact_scope=True,
    ),
    # 5. Cancel & Refund
    SalesforceInvocableSpec(
        tool_name="sf_preview_cancellation_refund",
        action_name="AgentCancellationPreviewAction",
        action_kind="apex",
        description=(
            "Calculate authoritative cancellation penalty and refund amount without modifying the booking. "
            "ALWAYS call BEFORE sf_cancel_booking."
        ),
        args_schema=BookingReferenceInput,
        domain="cancel_refund",
        mode="read",
        requires_contact_scope=True,
    ),
    SalesforceInvocableSpec(
        tool_name="sf_cancel_booking",
        action_name="AgentCancelBookingAction",
        action_kind="apex",
        description=(
            "Request cancellation of a booking, releasing seats and initiating refund. "
            "ALWAYS call sf_preview_cancellation_refund first. System pauses for human approval."
        ),
        args_schema=CancelBookingInput,
        domain="cancel_refund",
        mode="write",
        confirm_param="confirmCancellation",
        requires_contact_scope=True,
        record_ref_field="bookingReference",
        object_label="booking",
    ),
    SalesforceInvocableSpec(
        tool_name="sf_get_refund_status",
        action_name="AgentRefundStatusAction",
        action_kind="apex",
        description="Read persisted cancellation and refund status (Initiated/Processing/Settled/Failed) for a booking.",
        args_schema=BookingReferenceInput,
        domain="cancel_refund",
        mode="read",
        requires_contact_scope=True,
    ),
    # 6. Share Feedback & Support Escalation
    SalesforceInvocableSpec(
        tool_name="sf_submit_trip_review",
        action_name="AgentReviewSubmitAction",
        action_kind="apex",
        description=(
            "Request submission of a post-trip review (rating 1-5) for a Completed booking. "
            "System pauses for human approval."
        ),
        args_schema=SubmitReviewInput,
        domain="support",
        mode="write",
        confirm_param="confirmSubmit",
        requires_contact_scope=True,
        record_ref_field="bookingReference",
        object_label="booking",
    ),
    SalesforceInvocableSpec(
        tool_name="sf_create_support_case",
        action_name="AgentCreateCaseAction",
        action_kind="apex",
        description=(
            "Request creation of a routed Support Case linked to a booking for complaints, medical/emergency "
            "cancellations, refund failures, or visa rejections. System pauses for human approval."
        ),
        args_schema=CreateSupportCaseInput,
        domain="support",
        mode="write",
        requires_contact_scope=True,
        record_ref_field="bookingReference",
        object_label="booking",
    ),
    # 7. Grounded Itinerary Authoring (Optional Utilities)
    SalesforceInvocableSpec(
        tool_name="sf_build_itinerary_prompt",
        action_name="ItineraryPromptService",
        action_kind="apex",
        description="Build a grounded itinerary generation prompt from a booking's real package and destination facts.",
        args_schema=BuildItineraryPromptInput,
        domain="my_trip",
        mode="read",
    ),
    SalesforceInvocableSpec(
        tool_name="sf_save_itinerary_json",
        action_name="ItineraryService",
        action_kind="apex",
        description="Validate and save a day-by-day itinerary JSON plan to Itinerary__c records. System pauses for human approval.",
        args_schema=SaveItineraryJsonInput,
        domain="my_trip",
        mode="write",
        strict_sf_id_field="bookingId",
        object_label="booking",
    ),
)
