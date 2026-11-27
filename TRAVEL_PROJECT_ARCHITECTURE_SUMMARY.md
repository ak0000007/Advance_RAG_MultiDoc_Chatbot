# Travel Project (Wanderluxe Travel) — Features, Functions & Architecture Summary

> Purpose: Portable architectural reference of the Salesforce DX platform (`/home/akhilsaini/Travel Project`) designed to be dropped into `/home/akhilsaini/Advance_RAG_Chatbot` so external AI copilot integration and cross-repo architecture reviews have exact Salesforce ground truth.

---

## 1. Platform Overview & Stack

- **Format & API Version:** Salesforce DX (`sourceApiVersion: "67.0"`, metadata root `force-app/main/default`, config [sfdx-project.json](../sfdx-project.json)).
- **Tooling:** ESLint (`npm run lint`), LWC Jest (`npm test` via `sfdx-lwc-jest`), Prettier + `prettier-plugin-apex` (`npm run prettier:verify`).
- **Core Workspaces:**
  - **Internal Operations (`Travel_Operations` Lightning App):** Discovery (`Explore_And_Book`), `Flight_Finder`, `Booking_Record_Page` (**Booking 360** — 5 tabs + right sidebar), `Travel_Package_Record_Page`, and standard object tabs.
  - **Experience Cloud Portal (`Wanderluxe`):** Self-registration, sign-in, personalized package recommendations, and narrow Draft-only trip reservations (`TravelAuthController`, `TravelCommunityBookingController`, `travelCommunityHome` LWC).
  - **Autonomous AI Surface (Agentforce):** 17 `@InvocableMethod` Agentforce action classes + 2 grounded itinerary invocable services gated by `AgentActionSupport` and Custom Permission `Travel_Agent_Customer_Context`.
  - **External Integration Surface (Apex REST + Webhook):** 11 `@RestResource` endpoints covering CRM lookup/PATCH, Payment/Refund status, Offline trip bundles, and HMAC-signed payment webhooks.

---

## 2. End-to-End Functional Capabilities

| Capability Domain | User-Facing Features | Core Implementation |
| :--- | :--- | :--- |
| **Catalog & Discovery** | Filter destinations (Region/Climate/Budget), cross-filter active packages via LMS (`TravelContextChannel__c`), rule-based personalized ranking | `DestinationExplorer`, `desitinationExplorer`, `travelPackage`, `PackageRecommendationService` |
| **Booking Creation & Lifecycle** | Duplicate Draft/Confirmed guard, departure seat validation, Booking 360 management, Draft -> Confirmed -> Completed/Cancelled state machine | `bookingCreationForm`, `bookingService.trigger`, `bookingServiceHandler`, `DepartureInventoryService`, `DeparturePickerController` |
| **Pricing, FX & Coupons** | Server-side base/discount/tax/fee calculation (`USD` default, historical FX lock), single-coupon enforcement, approval-required high-value coupons | `BookingPricingService`, `CurrencyService`, `CouponRedemptionService`, `couponPanel` |
| **Travellers & Group Splits** | Passenger passport completeness gate on confirmation, equal/per-traveller cost split (`Group_Share__c`), organiser coverage, shared read-only itinerary | `TravellerService`, `GroupShareService`, `bookingTravellers`, `groupShares`, `groupItinerary` |
| **Stays & Flights** | Hotel search/attach with automatic booking total recalculation; flexible-date flight search (`Flight_Configuration__mdt`) + booking reservation (`Paid_Amount__c = 0`) | `HotelBookingController`, `hotelPicker`, `FlightSearchController`, `flightSearch`, `flightSearchResults` |
| **Payments, Refunds & Webhooks** | Two-step Authorize + Capture against `Payment_Gateway` Named Credential, balance calculation from ledger, tier-based cancellation penalty & async refund, HMAC-SHA256 webhook sync | `PaymentGatewayService`, `RefundService`, `CancellationPolicyService`, `PaymentWebhookResource`, `BookingCancellationController`, `bookingPaymentPanel`, `refundStatus`, `bokkingCancleScreen` |
| **Trip Hub, Docs & Visa** | Grounded per-day itinerary storage/regeneration, Visualforce PDF e-ticket & hotel voucher generation (`ContentDocumentLink` per booking), Visa document checklist & expiry warnings, 24h client-cached offline payload (ETag) | `ItineraryPromptService`, `ItineraryService`, `DocumentGenerationService`, `DocumentVaultController`, `VisaController`, `OfflineTripResource`, `TravelDocumentPdf.page`, `itineraryViewer`, `documentVault`, `visaTracker`, `offlineTrip` |
| **Support, Reviews & Nightly Ops** | Booking-linked Case creation routed via `Case_Routing__mdt`, post-trip verified review submission & back-office moderation, Price Alerts, 48h FIFO Waitlist offers, nightly payment reconciliation | `BookingSupportController`, `ReviewController`, `ReviewService`, `PriceAlertService`, `WaitlistPromotionService`, `NotificationService`, `Horizon3Scheduler` |
| **Agentforce Copilot** | Natural-language trip discovery, pricing quotes, Draft/Confirmed booking, hotel add-on, flight search, visa/itinerary/doc/refund lookups, payment authorization, cancellation preview/confirm, Case escalation | `AgentActionSupport` + 17 `Agent*Action` classes + `ItineraryPromptService` + `ItineraryService` |

---

## 3. Data Model & Configuration Architecture

### Core Custom Objects
- **Catalog & Schedule:** `Destination__c`, `Travel_Package__c`, `Departure__c`
- **Booking Core & Children (avoiding flat-field sprawl on `Booking__c`):**
  - `Booking__c` (tracks pricing breakdown, `Currency_Code__c`, `Exchange_Rate_Used__c`, `Paid_Amount__c`, `Balance_Due__c`, `AgentIdempotencyKey__c`, `Opportunity__c`, `Contact__c`)
  - `Traveller__c`, `Hotel_Booking__c`, `Flight__c`, `Itinerary__c`, `Group_Share__c`
  - `Payment__c` (includes `Gateway_Event_Id__c`, `Is_Refund__c`, `AgentIdempotencyKey__c`)
  - `Booking_Cancellation__c`, `Visa__c`, `Review__c`, `Coupon__c`, `Coupon_Redemption__c`
  - `Price_Alert__c`, `Waitlist_Entry__c`
- **Standard Objects Used:** `Contact` (traveller identity, preferences, `Loyalty_Tier__c`, `Lifetime_Spend__c`), `Account` (hotel inventory records + traveller household/bucket accounts), `Opportunity` + `OpportunityContactRole` (pipeline tracking; auto-closed to `Closed Won` by `PaymentGatewayService.syncBookingPaidAmount` when fully paid), `Case` (support & reconciliation escalation), `Knowledge__kav`.
- **Observability Objects:** `Integration_Log__c` (callout audit trail), `Notification_Log__c` (email/SMS dispatch log).

### Custom Metadata Types (`*_mdt` — Rules & Integration Config)
- `Tax_Rate__mdt` (`BookingPricingService`)
- `Booking_Discount__mdt` (`bookingServiceHandler`)
- `Exchange_Rate__mdt` (`CurrencyService`)
- `Cancellation_Refund_Calculation__mdt` (`CancellationPolicyService`)
- `Payment_Config__mdt` (`PaymentGatewayService`, `PaymentWebhookResource`)
- `Flight_Configuration__mdt` (`FlightSearchController`)
- `Case_Routing__mdt` (`BookingSupportController`, `PaymentReconciliationBatch`)
- `Community_Auth_Config__mdt` (`TravelAuthController`)

### Named Credentials
- `Payment_Gateway` (`SecuredEndpoint` referencing `ExternalCredential: Payment_Gateway`, used by `PaymentGatewayService`).

---

## 4. High-Level System Architecture

```
+-------------------------------------------------------------------------+
|                       SALESFORCE ORG (API v67.0)                        |
|                                                                         |
|  [Lightning Apps & Experience Cloud]        [Agentforce Service Agent]  |
|   - Explore & Book / Booking 360             - Travel_Agentforce_Agent  |
|   - LMS: TravelContextChannel__c             - Travel_Agentforce_Guest  |
|          FlightSearchChannel__c              - Custom Perm:             |
|   - Event Sync: RefreshEvent                   Travel_Agent_Customer_   |
|                 notifyRecordUpdateAvailable    Context (verifiedContact)|
|   - Wanderluxe LWR Auth & Reserve Flow                                  |
|                 |                                        |              |
|                 v                                        v              |
|  [Controllers & UI Entrypoints]             [17 Agent*Action Classes]   |
|   (with sharing, WITH USER_MODE, FLS)        -> AgentActionSupport      |
|                 |                                        |              |
|                 +--------------------+-------------------+              |
|                                      |                                  |
|                                      v                                  |
|  [Domain Services & Trigger Orchestration]                              |
|   - bookingService.trigger -> bookingServiceHandler                     |
|   - BookingPricingService / CurrencyService / CancellationPolicyService |
|   - DepartureInventoryService (FOR UPDATE) / CouponRedemptionService    |
|   - TravellerService / GroupShareService / WaitlistPromotionService     |
|   - PaymentGatewayService -> Payment_Gateway NamedCred + IntegrationLog |
|   - RefundService -> RefundProcessingQueueable / DocumentGen / Notify   |
|                                                                         |
|  [Scheduled Batch Layer: Horizon3Scheduler]                             |
|   - PriceAlertBatch -> WaitlistExpiryBatch -> LoyaltyTierBatch          |
|   - PaymentReconciliationBatch (creates deduplicated Payment Case)      |
|                                                                         |
|  [Direct REST Endpoints (/services/apexrest/*)]                         |
|   - Webhook: POST /payments/webhook/ (HMAC-SHA256, FOR UPDATE replay)   |
|   - Offline: GET  /Offline/Trip/* (ETag + private cache)                |
|   - Legacy Agent CRUD: /AgentOpportunities/*, /Opportunity/StatusUpdate/*,|
|     /Agent/Booking/*, /Agent/TravelPackage/*, /Agent/Payment/*,         |
|     /Agent/Refund/Status/*  (assigned via Travel_Agent_API permset)     |
+-------------------------------------------------------------------------+
```

---

## 5. Complete Code & Metadata Inventory

### A. Triggers & Core Domain / Controller Classes
- **Triggers:**
  - `bookingService.trigger` (`before insert`, `before update`, `after update` on `Booking__c`) -> `bookingServiceHandler`
  - `FlightStatusTrigger.trigger` -> `FlightStatusNotificationHandler`
- **Core Services & Controllers:**
  - `bookingServiceHandler` — Draft/Confirmation validation gates (Travellers, Group Shares, Visa expiry/approval, Coupon approval), pricing calculation, inventory reconciliation, cancellation & async queueables (`RefundProcessingQueueable`, `DocumentGenerationQueueable`, `NotificationDispatchQueueable`).
  - `BookingPricingService` — Authoritative base/discount/tax/fee/total computation; defaults `Currency_Code__c = 'USD'`, `Exchange_Rate_Used__c = 1`.
  - `CurrencyService` — Read-only / booking FX conversion via `Exchange_Rate__mdt` (fails closed on missing rate; platform Multi-Currency not enabled).
  - `DepartureInventoryService` — Locks `Departure__c` rows `FOR UPDATE` and reconciles `Seats_Sold__c` on `Confirmed`/`Completed` transitions.
  - `CouponRedemptionService` — Single-coupon enforcement, `FOR UPDATE` on `Coupon__c`, loyalty-tier check, approval gate flag (`Discount_Approval_Required__c`), reversal on removal/cancel.
  - `TravellerService` — Enforces complete traveller count & valid passport expiry against `Booking__c.Number_of_Travelers__c`.
  - `GroupShareService` — Equal split creation, `FOR UPDATE` share payments, organiser coverage, and minimal isolated `private without sharing class ItineraryReader` after strict caller/share verification.
  - `PaymentGatewayService` — Gateway authorize/capture/refund callouts (`Payment_Config__mdt` / `Payment_Gateway`), logs to `Integration_Log__c`, updates `Booking__c.Paid_Amount__c` & closes linked `Opportunity` (`Closed Won`) on settlement.
  - `CancellationPolicyService` — Tiered refund/penalty calculation from `Cancellation_Refund_Calculation__mdt` (with 100% emergency override).
  - `RefundService` — Executes refunds idempotently (`AgentIdempotencyKey__c = 'refund-' + cancellation.Id`) and persists `Settled` / `Failed` / `Not Due` state.
  - `BookingCancellationController` — `CalculateSummary` + `confirmCancellation` backing the `Booking__c.Cancel_Booking` quick action.
  - `DeparturePickerController` — Lists active future departures & persists departure selection.
  - `HotelBookingController` — Searches hotel inventory (on `Account`) and attaches/removes `Hotel_Booking__c` stays with server-side total recalculation.
  - `FlightSearchController` — Calls flight provider via `Flight_Configuration__mdt`, caches/falls back to demo simulator (`isSimulated`), reserves flights onto `Booking__c` with `Paid_Amount__c = 0`.
  - `DestinationExplorer` / `PackageRecommendationService` — Catalogue query + deterministic multi-signal package scoring (`budget`, `season`, `history`, `rating`, `interests`, `pace`).
  - `ItineraryPromptService` & `ItineraryService` — `@InvocableMethod` grounded prompt builder + structured JSON-to-`Itinerary__c` validator (`PROMPT_VERSION = 'itinerary-grounded-v2'`, `MAX_DAYS = 30`, per-day regeneration, unverified destination flagging).
  - `DocumentGenerationService` & `TravelDocumentPdfController` — Renders `TravelDocumentPdf.page` into `ContentVersion` (`E-Ticket` / `Hotel Voucher`) linked idempotently to `Booking__c` with `Retention_Until__c` (2555 days).
  - `DocumentVaultController` & `VisaController` — Scoped booking file listings and visa timeline/checklist tracking with warning thresholds.
  - `BookingSupportController` — Case creation linked to `Booking__c` & `Contact`, queue assignment via `Case_Routing__mdt`.
  - `ReviewController` & `ReviewService` — Post-trip reviews where `Is_Verified__c` derives strictly from `Completed` booking status and `Is_Published__c` requires back-office moderation.
  - `PriceAlertService`, `WaitlistPromotionService`, `NotificationService` — Alert subscriptions, FIFO waitlist 48-hour seat offer cascade (`OFFER_WINDOW_HOURS = 48`), templated email notifications logged to `Notification_Log__c`.
  - `TravelAuthController` & `TravelCommunityBookingController` — Branded Experience Cloud login/registration (`Community_Auth_Config__mdt`, bucket account fallback `Wanderluxe Travellers`, `Travel_Community_Traveller` assignment) + restricted Draft-only self-service reservations (1–8 guests, server-side room supplements).
  - **Batches & Scheduler (`Horizon3Scheduler`):** `PriceAlertBatch`, `WaitlistExpiryBatch`, `LoyaltyTierBatch`, `PaymentReconciliationBatch`.

### B. Agentforce Action Catalogue (17 `@InvocableMethod` Actions + Grounded Itinerary)
All customer-facing actions share [AgentActionSupport.cls](../force-app/main/default/classes/AgentActionSupport.cls):
- Checks `FeatureManagement.checkPermission('Travel_Agent_Customer_Context')`.
- If running in customer context with blank/non-Contact `verifiedContactId`, throws `AUTH_REQUIRED`.
- Queries bookings via `bookingByReference` with `WITH USER_MODE` and `Booking__c.Contact__c == verifiedContactId` (preventing cross-customer IDOR probing).

| Apex Class | Invocable Label | Safety / Design Behavior |
| :--- | :--- | :--- |
| `AgentSearchTripsAction` | `Search Trips and Departures` | Filters active packages & departures with available seats |
| `AgentQuoteTripAction` | `Quote Trip Price` | Uses `BookingPricingService` + `CurrencyService` (indicative FX only) |
| `AgentCreateBookingAction` | *(Create Booking)* | Never takes prices; Draft-first; `confirmBooking=true` triggers full validation; idempotency key support |
| `AgentGetBookingAction` | `Get Booking Details` | Unified grounded payload (booking, pricing, travellers, flights, hotels) |
| `AgentCancellationPreviewAction` | `Preview Cancellation Refund` | Server-side penalty/refund preview via `CancellationPolicyService` |
| `AgentCancelBookingAction` | `Cancel Booking` | Double confirmation (`confirmCancellation=true`); returns `ESCALATION_REQUIRED` on emergency claims instead of auto-waiving penalty |
| `AgentFlightSearchAction` | `Search Flights` | `callout=true`; blocks simulated fallback (`isSimulated=true` returns `success=false` so agent never hallucinates fake flights as bookable) |
| `AgentHotelSearchAction` | `Search Hotels` | Reads `HotelBookingController.searchHotels` |
| `AgentAddHotelAction` | *(Add Hotel Stay)* | Re-queries hotel nightly rate server-side; idempotent duplicate-stay guard |
| `AgentVisaStatusAction` | `Get Visa Status` | Returns checklist progress, missing docs, expiry/decision warning flags |
| `AgentItineraryAction` | `Get Trip Itinerary` | Reads persisted `Itinerary__c` days (whole plan or single day) |
| `AgentDocumentsAction` | `Get Travel Documents` | Returns `ContentDocument` metadata titles/types without exposing raw file bytes |
| `AgentReviewSubmitAction` | `Submit Trip Review` | Derives `Is_Verified__c` server-side; stays unpublished pending human moderation |
| `AgentRefundStatusAction` | `Get Refund Status` | Reads async `Booking_Cancellation__c` refund lifecycle |
| `AgentCreateCaseAction` | `Create Support Case` | Delegates to `BookingSupportController` (`Case_Routing__mdt`) |
| `AgentCreatePaymentLinkAction` | `Authorize Trip Payment` | `callout=true`; computes `Balance_Due__c` server-side, never accepts card numbers/amounts from chat |
| `AgentSendNotificationAction` | `Send Booking Notification` | Sends approved templates (`BOOKING_CONFIRMED`, `DEPARTURE_REMINDER`, `VISA_REMINDER`, `REFUND_SETTLED`) via `NotificationService` |
| `ItineraryPromptService` / `ItineraryService` | Grounded prompt + save | Builds factual prompt from SF records & persists validated `Itinerary__c` |

### C. Apex REST Surface (`/services/apexrest/*`)
| Endpoint URL Mapping | Apex Class | Method(s) | Auth / Security / Behavior Notes |
| :--- | :--- | :--- | :--- |
| `/payments/webhook/*` | `PaymentWebhookResource` | `POST` | Fail-closed constant-time HMAC-SHA256 (`X-Signature`, `X-Timestamp` <=300s), `Gateway_Event_Id__c` idempotency, `FOR UPDATE`, calls `PaymentGatewayService.syncBookingPaidAmount` |
| `/Offline/Trip/*` | `OfflineTripResource` | `GET` | `WITH USER_MODE`, ETag + `Cache-Control: private`, returns booking/itinerary/docs/visas without raw payment card data |
| `/AgentOpportunities/*` | `AgentOpportunityAPI` | `GET` | Returns direct JSON `{success, errorMessage, data}` (not double-serialized); dynamic SOQL with `escapeSingleQuotes` + `stripInaccessible`, omits `WITH USER_MODE` |
| `/Opportunity/StatusUpdate/*` | `OpportunityStatusAPI` | `PATCH` | Idempotent via `Idempotency-Key` -> `Opportunity.AgentIdempotencyKey__c`; `{isSuccess, statusCode, message}` |
| `/Agent/Booking/Get/*` | `BookingGetAPI` | `GET` | Double-serialized `JSON.serialize(ApiResponse)`, `WITH USER_MODE`, `stripInaccessible`; **returns HTTP 404 when unfiltered list is empty** |
| `/Agent/Booking/Update/*` | `BookingUpdateAPI` | `PATCH` | Direct field updates + `AgentIdempotencyKey__c`; lacks `FOR UPDATE`, overwrites `AgentIdempotencyKey__c` even if header is null, uncaught `Date.valueOf` throws HTTP 500 |
| `/Agent/TravelPackage/Get/*` | `TravelPackageGetAPI` | `GET` | Double-serialized JSON, `WITH USER_MODE`, `Is_Active__c = true` list; **returns HTTP 404 when empty** |
| `/Agent/TravelPackage/Update/*` | `TravelPackageUpdateAPI` | `PATCH` | Updates package fields including `Minimum_Age__c` (`String.valueOf`) |
| `/Agent/Payment/Get/*` | `PaymentGetAPI` | `GET` | Double-serialized JSON, `WITH USER_MODE`; **returns HTTP 404 when empty** |
| `/Agent/Payment/Update/*` | `PaymentUpdateAPI` | `PATCH` | **Directly patches `Status__c`, `Amount__c`, `Is_Refund__c`, `Refund_Reference__c` without calling `PaymentGatewayService` or `RefundService`** |
| `/Agent/Refund/Status/*` | `RefundStatusAPI` | `GET` | Read-only refund status lookup `WITH USER_MODE` |

### D. Lightning Web Components (`lwc/`), FlexiPages & Channels
- **LMS Channels:** `TravelContextChannel__c` (`destinationId`, `destinationName`, `contactId`), `FlightSearchChannel__c` (search params across `flightSearch` -> `flightSearchResults`).
- **Explore & Book / Flight Finder LWCs:** `desitinationExplorer`, `travelPackage`, `bookingCreationForm`, `bookingDatatable`, `flightSearch`, `flightSearchResults`.
- **Booking 360 (`Booking_Record_Page`) & Package Page (`Travel_Package_Record_Page`) LWCs:** `departurePicker`, `couponPanel`, `bookingPaymentPanel`, `bookingTravellers`, `groupShares`, `groupItinerary`, `hotelPicker`, `itineraryViewer`, `documentVault`, `visaTracker`, `offlineTrip`, `bookingSupport`, `refundStatus` (conditionally visible when `Status__c == 'Cancelled'`), `bokkingCancleScreen` (`Booking__c.Cancel_Booking` quick action), `reviewList`, `priceAlertPanel`, `waitlistPanel`.
- **Experience Cloud LWC:** `travelCommunityHome`.
- **Cross-Widget Sync:** Components invalidate Lightning Data Service via `notifyRecordUpdateAvailable` and broadcast/listen via `lightning/refresh` (`RefreshEvent`, `registerRefreshHandler`).

### E. Permission Sets
| Permission Set | Target Persona | Key Security Posture |
| :--- | :--- | :--- |
| `Travel_Back_Office` | Internal Ops Staff | Full operational CRUD/FLS across bookings, cancellations, coupons, group shares, hotels, payments, visas, reviews, logs |
| `Travel_Community_Traveller` | Authenticated Portal User | Read-mostly on bookings/itinerary/payments/docs; creates Cases, Reviews, Travellers, Waitlist, Price Alerts; self-service Draft bookings go via `TravelCommunityBookingController` |
| `Travel_Agentforce_Agent` | Authenticated Service Agent | Least-privilege CRU + 17 `Agent*Action` classes + `Knowledge__kav` read + Custom Permission `Travel_Agent_Customer_Context` |
| `Travel_Agentforce_Guest` | Public Site Visitor | Read-only catalogue (`Destination__c`, `Travel_Package__c`, `Departure__c`), `AgentSearchTripsAction`, `AgentQuoteTripAction`, `TravelAuthController`, `Travel_Agent_Customer_Context` |
| `Travel_Agent_API` | External AI / REST Integration | **Important Known Gaps (see Section 6)** — intended for external `/services/apexrest/Agent*` calls |

---

## 6. Critical Contracts & Known Gaps (Essential for External Chatbot / Agentforce Integration)

When wiring `/home/akhilsaini/Advance_RAG_Chatbot` to call this Salesforce project (especially when planning to invoke **Agentforce from outside Salesforce**), account for these verified constraints on disk:

1. **Currency Standardization (`USD`, not `₹`):**
   `BookingPricingService` defaults `Currency_Code__c = 'USD'` and platform Multi-Currency (`CurrencyIsoCode`) is deliberately disabled (`GEMINI.md`). Any external UI/tool displaying amounts must read `Currency_Code__c` dynamically.
2. **Identity & IDOR Contract (`Contact__c` vs `Account`):**
   Customer security in `Travel Project` (`AgentActionSupport`, `GroupShareService`, `TravelCommunityBookingController`) is **Contact-scoped** (`verifiedContactId`), NOT `Account`-scoped (`Travel_Package__c` only references `Account__c` loosely for hotel demo records). External callers invoking Agentforce must verify user identity server-side and bind `verifiedContactId` in **trusted session context variables**, never via free-text prompts.
3. **`Travel_Agent_API` Permission Set Bugs (Blocks Pure Least-Privilege External REST):**
   - Missing `<objectPermissions>` for `Opportunity` despite granting `AgentOpportunityAPI` & `OpportunityStatusAPI`.
   - Missing `<fieldPermissions>` for optional `AgentIdempotencyKey__c` and most patched fields (`Status__c`, `Amount__c`, etc.), causing `System.QueryException` (HTTP `403`) under `WITH USER_MODE`.
   - Grants `<viewAllRecords>true</viewAllRecords>` across `Booking__c` & `Payment__c` without `Contact__c` ownership enforcement, and all 8 Apex REST test classes run in Admin context without `System.runAs()`.
4. **REST vs Agentforce Guardrail Parity:**
   - Calling `PaymentUpdateAPI` directly bypasses `PaymentGatewayService` & `RefundService`. Routing external AI actions to **Agentforce** (or thin `@RestResource` wrappers over `Agent*Action` / service classes) eliminates financial & IDOR bypasses.
   - Direct `BookingGetAPI` / `TravelPackageGetAPI` / `PaymentGetAPI` currently return **HTTP 404** when unfiltered lists are empty (crashing strict `raise_for_status()` HTTP clients).
5. **Current Repo Verification & Deployment Baseline (`documentation/travel-platform-e2e-testing-guide.html`):**
   - **Local LWC:** `10/10` Jest suites (`22/22` tests) passed; ESLint `0` errors (recorded 2026-11-23).
   - **Agentforce Phase 0 Validation (`0AfdL00000ie6LWSAY`):** Dry-run validated cleanly (`24/24` components, `65/65` scoped Apex tests passing across `AgentActionSecurityTest`, `AgentActionsTest`, `FlightSearchControllerTest`, `PaymentGatewayServiceTest`, `PaymentWebhookResourceTest`, `HotelBookingControllerTest`) — **not yet live-deployed** to org `tarvel`.
   - **Org-Wide `RunLocalTests` Debt:** Pre-existing untouched org/test failures exist in `tarvel` across 10 suites (`NotificationServiceTest`, `RefundServiceTest`, `NotificationBatchTest`, `OfflineTripResourceTest`, `WaitlistPromotionServiceTest`, `GroupShareServiceTest`, `ItineraryServiceTest`, `PriceAlertBatchTest`, `BookingSupportControllerTest`, `LoyaltyTierBatchTest`) plus `0%`-covered `FlightStatusTrigger`.
