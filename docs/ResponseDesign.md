# Response Structure Design

To support the requirements of recommending wine tour packages and building bespoke winery experiences, the Agent's response needs to be structured to support dynamic UI rendering.

## Core Response Object

Every response from the Agent to the UI should follow a standard envelope:

```typescript
interface AgentResponse {
  id: string;
  timestamp: string;
  type:
    | "text"
    | "package_recommendation"
    | "bespoke_builder"
    | "bespoke_iteration";
  message: string; // The conversational text from the agent
  payload: PackageRecommendationPayload | BespokeBuilderPayload | null;
  suggestedActions: Action[]; // Quick reply buttons or actions
}

interface Action {
  label: string;
  value: string; // The value to send back to the agent if clicked
  type: "button" | "link";
}
```

## Capability / Identity Responses

When the user asks broad intent questions (e.g., "What can you do?" or "Who am I talking to?"), respond with a lightweight `text` envelope that first explains who the agent is and the types of support it offers. Do **not** jump directly into package recommendations in this state—wait until the user signals an interest category or location. This means no downstream tooling (package search, bespoke builder bootstrap, location lookups, etc.) should be invoked yet; the agent should simply answer from cached identity/competency copy.

### Example Intro Response

```json
{
  "id": "resp_intro_001",
  "timestamp": "2024-06-13T09:55:21Z",
  "type": "text",
  "message": "I'm Odyssia, your winery experience concierge. I can suggest curated packages, help you build bespoke itineraries, or answer questions about specific locations. What would you like to explore?",
  "payload": null,
  "suggestedActions": [
    {
      "label": "Show popular experiences",
      "value": "show_packages",
      "type": "button"
    },
    {
      "label": "Build something custom",
      "value": "start_bespoke",
      "type": "button"
    }
  ]
}
```

Only transition into `package_recommendation` or `bespoke_builder` types after the user indicates a concrete preference (interest, destination, group info, etc.). Until then, keep `payload` as `null`, `type` as `text`, and reuse the intro copy (plus suggested actions) so the UI never renders recommendation cards prematurely.

## 1. Package Recommendation Payload

Used when the agent suggests pre-built wine tour packages.

```typescript
interface PackageRecommendationPayload {
  title: string; // e.g., "Top Picks for your Napa Valley Trip"
  packages: TravelPackage[];
}

interface TravelPackage {
  id: string;
  name: string;
  description: string;
  imageUrl: string;
  price: {
    amount: number;
    currency: string;
  };
  duration: {
    days: number;
    nights: number;
  };
  highlights: string[]; // e.g., ["Private Sommelier", "Barrel Tasting"]
  rating?: number;
  tags: string[]; // e.g., ["Red Wine", "Luxury", "Old World"]
}
```

## 2. Bespoke Package Builder/Iteration Payload

Used when the user is building a custom package for a specific winery or wine region by selecting from its available offerings.

```typescript
interface BespokeBuilderPayload {
  status: 'draft' | 'review' | 'finalized' | 'enquiry';
  currentDraft: BespokePackage;
  modifications?: {
    // Highlights what changed in this iteration
    added: string[];
    removed: string[];
    updated: string[];
  };
  // Suggestions or categories of things available to add at this location
  availableCategories?: {
    name: string; // e.g., "Tastings", "Tours", "Dining"
    offerings: Offering[];
  }[];
  enquiry?: EnquirySummary;
}

interface BespokePackage {
  id: string;
  name: string; // e.g., "My Custom Bordeaux Experience"
  location: {
    id: string;
    name: string; // e.g., "Château Margaux"
    description: string;
    imageUrl?: string;
  };
  totalPriceEstimate: {
    amount: number;
    currency: string;
    isEstimate: boolean; // Explicitly flag if this is just an estimate
  };
  summary?: string; // short enquiry summary when status === 'enquiry'
  businessCapabilities?: string[]; // human-readable services pulled from bespoke variables
  // The specific items selected for this package
  selectedOfferings: Offering[];
  // Special requests made by the user (may or may not be offered by the business)
  specialRequests: SpecialRequest[];
  preferences: {
    budget: string;
    participants: number;
    interests: string[];
  };
}

interface Offering {
  id: string;
  name: string; // e.g., "Grand Cru Tasting", "Vineyard Walk"
  description: string;
  category: 'tasting' | 'tour' | 'dining' | 'accommodation' | 'transport' | 'service';
  // Price is optional as not everything has a fixed price
  price?: {
    amount: number;
    currency: string;
  };
  imageUrl?: string;
  attributes?: Record<string, string>; // e.g., { "Duration": "2 hours", "Wines": "5 Varietals" }
}

interface SpecialRequest {
  id: string;
  description: string; // e.g., "Meet the winemaker", "Vegan cheese pairing"
  // Status tracks if the request is acknowledged or feasible
  status: 'pending' | 'acknowledged' | 'unavailable';
}

interface EnquirySummary {
  title: string; // e.g., "Bespoke enquiry with Appellation Wine Tours"
  summary: string; // short narrative shown at the top of the enquiry card
  operator: {
    name: string;
    reason?: string; // why this operator was selected
    hasBespoke?: boolean;
  };
  businessCapabilities: string[]; // list of services they already provide
  matchedRequests?: string[]; // subset of the user's requests already covered
  specialRequests: SpecialRequest[]; // unresolved asks requiring follow-up
}

When `status === 'enquiry'`, the UI should prioritize the `enquiry` object to
render a lightweight card (title, short narrative, operator context, "what they
can do" bullets, and special requests that require manual confirmation) before
falling back to the richer builder UI. This mirrors the bespoke enquiry mockup
shared in design reviews.
```

## JSON Examples

### 1. Package Recommendation Response

```json
{
  "id": "resp_12345",
  "timestamp": "2023-10-27T10:00:00Z",
  "type": "package_recommendation",
  "message": "Based on your interest in bold reds and historic estates, here are my top 3 recommendations for Bordeaux.",
  "payload": {
    "title": "Bordeaux Legends",
    "packages": [
      {
        "id": "pkg_bordeaux_01",
        "name": "Left Bank Grand Cru Tour",
        "description": "A journey through the prestigious Médoc region featuring Cabernet Sauvignon dominant blends.",
        "imageUrl": "https://example.com/medoc-vineyard.jpg",
        "price": { "amount": 1500, "currency": "EUR" },
        "duration": { "days": 3, "nights": 2 },
        "highlights": [
          "Château Margaux Visit",
          "Private Driver",
          "Gourmet Lunch"
        ],
        "rating": 4.9,
        "tags": ["Luxury", "Red Wine", "History"]
      }
    ]
  },
  "suggestedActions": [
    {
      "label": "I want to build my own",
      "value": "start_bespoke_bordeaux",
      "type": "button"
    }
  ]
}
```

### 2. Bespoke Builder Response (Initial Draft)

**User:** "I want to create a custom experience at Domaine de Odyssia in Napa."

```json
{
  "id": "resp_67890",
  "timestamp": "2023-10-27T10:05:00Z",
  "type": "bespoke_builder",
  "message": "Excellent choice. Domaine de Odyssia offers some exquisite Cabernet Sauvignons. I've started a draft. Would you like to start with a tasting or a vineyard tour?",
  "payload": {
    "status": "draft",
    "currentDraft": {
      "id": "draft_napa_001",
      "name": "Custom Napa Experience",
      "location": {
        "id": "loc_domaine_odyssia",
        "name": "Domaine de Odyssia",
        "description": "A hillside estate known for its volcanic soil and premium reds.",
        "imageUrl": "https://example.com/domaine-odyssia.jpg"
      },
      "totalPriceEstimate": {
        "amount": 0,
        "currency": "USD",
        "isEstimate": true
      },
      "preferences": {
        "budget": "luxury",
        "participants": 4,
        "interests": ["Red Wine", "Education"]
      },
      "selectedOfferings": [],
      "specialRequests": []
    },
    "availableCategories": [
      {
        "name": "Tastings",
        "offerings": [
          {
            "id": "off_tasting_reserve",
            "name": "Reserve Flight",
            "description": "Taste 5 of our single-vineyard Cabernet Sauvignons.",
            "category": "tasting",
            "price": { "amount": 75, "currency": "USD" },
            "attributes": { "Duration": "60 mins" }
          },
          {
            "id": "off_tasting_library",
            "name": "Library Vintage Pour",
            "description": "Exclusive tasting of 3 vintage wines from our cellar.",
            "category": "tasting",
            "price": { "amount": 120, "currency": "USD" },
            "attributes": { "Duration": "90 mins" }
          }
        ]
      },
      {
        "name": "Tours",
        "offerings": [
          {
            "id": "off_tour_cave",
            "name": "Private Cave Expedition",
            "description": "Explore our underground aging caves with a wine educator.",
            "category": "tour",
            "price": { "amount": 50, "currency": "USD" },
            "attributes": { "Duration": "45 mins" }
          }
        ]
      }
    ]
  },
  "suggestedActions": [
    {
      "label": "Select Reserve Flight",
      "value": "add_offering_tasting_reserve",
      "type": "button"
    },
    {
      "label": "Select Cave Tour",
      "value": "add_offering_tour_cave",
      "type": "button"
    }
  ]
}
```

### 2b. Bespoke Enquiry Response (Operator Card)

Used when the agent needs to summarize an enquiry instead of constructing a
full builder flow. Mirrors the design mock that highlights the operator, a
short justification, what the operator can do, and which requests still need
manual confirmation.

```json
{
  "id": "resp_enquiry_202",
  "timestamp": "2023-10-27T10:06:00Z",
  "type": "bespoke_builder",
  "message": "Your request is best handled as a bespoke enquiry. I've outlined what Appellation Wine Tours can cover and flagged the items that need confirmation.",
  "payload": {
    "status": "enquiry",
    "currentDraft": {
      "id": "enquiry_loc_appellation",
      "name": "Bespoke enquiry with Appellation Wine Tours",
      "location": {
        "id": "loc_appellation",
        "name": "Appellation Wine Tours",
        "description": "Bespoke Hawke's Bay itineraries with private vineyard access.",
        "imageUrl": "https://example.com/hawkes-bay.jpg"
      },
      "summary": "Your request will be sent to Appellation Wine Tours for 4 guests. Budget preference: luxury. Key priorities: helicopter arrival, vineyard privacy, flexible tasting pace.",
      "businessCapabilities": [
        "Helicopter arrival coordination",
        "Private cellar and vineyard access",
        "Guided tasting programs tailored to preference",
        "Flexible dietary menus"
      ],
      "totalPriceEstimate": {
        "amount": 0,
        "currency": "NZD",
        "isEstimate": true
      },
      "selectedOfferings": [],
      "specialRequests": [
        {
          "id": "req_1",
          "description": "Michelin-level picnic setup",
          "status": "pending"
        }
      ],
      "preferences": {
        "budget": "luxury",
        "participants": 4,
        "interests": ["helicopter arrival", "private vineyard", "food pairing"]
      }
    },
    "availableCategories": [],
    "enquiry": {
      "title": "Bespoke enquiry with Appellation Wine Tours",
      "message": "Hi Appellation Wine Tours, I'm interested in a bespoke experience for 4 guests. Key interests: helicopter arrival, vineyard privacy, and flexible tasting pace. Special requests to confirm: Michelin-level picnic setup; Budget preference: luxury.",
      "summary": "Your request will be sent to Appellation Wine Tours for 4 guests...",
      "operator": {
        "name": "Appellation Wine Tours",
        "reason": "They already support helicopter arrival, private vineyard access, and flexible pacing.",
        "hasBespoke": true
      },
      "businessCapabilities": [
        "Helicopter arrival coordination",
        "Private cellar and vineyard access",
        "Guided tasting programs tailored to preference",
        "Flexible dietary menus"
      ],
      "matchedRequests": [
        "Helicopter arrival coordination",
        "Private cellar and vineyard access"
      ],
      "specialRequests": [
        {
          "id": "req_1",
          "description": "Michelin-level picnic setup",
          "status": "pending"
        }
      ]
    }
  },
  "suggestedActions": [
    { "label": "Send enquiry", "value": "confirm_enquiry", "type": "button" },
    { "label": "Revise brief", "value": "update_enquiry", "type": "button" }
  ]
}
```

### 3. Bespoke Iteration Response (With Special Requests)

**User:** "I'll take the Library Vintage Pour. Also, can we meet the winemaker? And we need a cheese platter, no blue cheese."

```json
{
  "id": "resp_11223",
  "timestamp": "2023-10-27T10:07:00Z",
  "type": "bespoke_iteration",
  "message": "I've added the Library Vintage Pour for your group. I've also noted your request to meet the winemaker and for a cheese platter without blue cheese.",
  "payload": {
    "status": "draft",
    "currentDraft": {
      "id": "draft_napa_001",
      "name": "Custom Napa Experience",
      "location": {
        "id": "loc_domaine_odyssia",
        "name": "Domaine de Odyssia",
        "description": "A hillside estate known for its volcanic soil and premium reds.",
        "imageUrl": "https://example.com/domaine-odyssia.jpg"
      },
      "totalPriceEstimate": {
        "amount": 480,
        "currency": "USD",
        "isEstimate": true
      },
      "preferences": {
        "budget": "luxury",
        "participants": 4,
        "interests": ["Red Wine", "Education"]
      },
      "selectedOfferings": [
        {
          "id": "off_tasting_library",
          "name": "Library Vintage Pour",
          "description": "Exclusive tasting of 3 vintage wines from our cellar.",
          "category": "tasting",
          "price": { "amount": 120, "currency": "USD" },
          "attributes": { "Duration": "90 mins" }
        }
      ],
      "specialRequests": [
        {
          "id": "req_001",
          "description": "Meet the winemaker",
          "status": "pending"
        },
        {
          "id": "req_002",
          "description": "Cheese platter (No blue cheese)",
          "status": "acknowledged"
        }
      ]
    },
    "modifications": {
      "added": [
        "Library Vintage Pour",
        "Special Request: Meet the winemaker",
        "Special Request: No blue cheese"
      ],
      "removed": [],
      "updated": ["Total Price Estimate"]
    }
  },
  "suggestedActions": [
    { "label": "Add Lunch", "value": "show_dining_options", "type": "button" },
    {
      "label": "Finalize Package",
      "value": "finalize_package",
      "type": "button"
    }
  ]
}
```
