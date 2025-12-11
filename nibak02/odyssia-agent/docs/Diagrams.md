# System Diagrams

## 1. High-Level Architecture

This diagram shows how the User interacts with the Odyssia Agent system. The Frontend renders the dynamic JSON payloads provided by the Agent, while the Agent manages state and logic via the Database.

```mermaid
graph TD
    User[User] -->|Interacts| Client[Frontend Client (Next.js)]
    
    subgraph "Odyssia System"
        Client -->|Sends Messages/Actions| API[API Gateway]
        API -->|Routes Request| Agent[Agent Core (LLM)]
        
        Agent -->|Reads/Writes History| DB[(Database)]
        Agent -->|Fetches Winery Data| Inventory[Winery Inventory/Knowledge Base]
        
        DB -->|Stores Sessions & Messages| DB
    end
    
    Agent -->|Returns JSON Response| API
    API -->|Delivers Payload| Client
    Client -->|Renders Dynamic UI| User
```

## 2. User Workflow: Bespoke Package Creation

This sequence diagram illustrates the flow of creating a custom wine tour package, from the initial request to finalizing the itinerary.

```mermaid
sequenceDiagram
    participant U as User
    participant FE as Frontend (UI)
    participant A as Agent (Backend)
    participant DB as Database

    Note over U, A: Phase 1: Initiation
    U->>FE: "I want a custom tour at Domaine de Odyssia"
    FE->>A: Send Message (Content: "Custom tour...")
    A->>DB: Create New Session / Save Message
    A->>A: Analyze Request & Initialize Draft
    A->>DB: Save Response (Type: bespoke_builder)
    A-->>FE: Return JSON (Initial Draft + Available Categories)
    FE-->>U: Render "Bespoke Builder" Card (Draft Status)

    Note over U, A: Phase 2: Iteration (Selection)
    U->>FE: Clicks "Add Reserve Tasting"
    FE->>A: Send Action (Value: "add_offering_tasting_reserve")
    A->>DB: Fetch Current Draft State
    A->>A: Update Draft (Add Item, Recalculate Price)
    A->>DB: Save Response (Type: bespoke_iteration)
    A-->>FE: Return JSON (Updated Draft with Modifications)
    FE-->>U: Update UI (Show Item Added, New Price)

    Note over U, A: Phase 3: Special Requests
    U->>FE: Types "Can we meet the winemaker?"
    FE->>A: Send Message
    A->>DB: Fetch Current Draft State
    A->>A: Add Special Request to Draft
    A->>DB: Save Response (Type: bespoke_iteration)
    A-->>FE: Return JSON (Updated Draft with Special Request)
    FE-->>U: Update UI (Show Request "Pending")

    Note over U, A: Phase 4: Finalization
    U->>FE: Clicks "Finalize Package"
    FE->>A: Send Action (Value: "finalize_package")
    A->>DB: Update Draft Status to 'Finalized'
    A-->>FE: Return JSON (Status: Finalized, Booking Instructions)
    FE-->>U: Show "Booking Confirmed" / Payment Screen
```

## 3. Data Flow: Rendering Dynamic UI

This diagram details how the JSON payload is transformed into the visual interface.

```mermaid
flowchart LR
    subgraph "Agent Response"
        JSON[JSON Payload]
        Type[Message Type: bespoke_iteration]
    end

    subgraph "Frontend Router"
        Check{Check Type}
        JSON --> Check
        Type --> Check
    end

    subgraph "Component Registry"
        Builder[BespokeBuilder Component]
        Recs[PackageList Component]
        Chat[SimpleText Component]
    end

    Check -->|Type = bespoke_iteration| Builder
    Check -->|Type = package_recommendation| Recs
    Check -->|Type = text| Chat

    Builder -->|Props: currentDraft| UI[Rendered UI]
    Recs -->|Props: packages| UI
    Chat -->|Props: message| UI
```
