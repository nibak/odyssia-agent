# Response Structure Design

To support the requirements of recommending wine tour packages and building bespoke winery experiences, the Agent's response needs to be structured to support dynamic UI rendering.

## Core Response Object

Every response from the Agent to the UI should follow a standard envelope:

```typescript
interface AgentResponse {
  id: string;
  timestamp: string;
  type: 'text' | 'package_recommendation' | 'bespoke_builder' | 'bespoke_iteration';
  message: string; // The conversational text from the agent
  payload: PackageRecommendationPayload | BespokeBuilderPayload | null;
  suggestedActions: Action[]; // Quick reply buttons or actions
}

interface Action {
  label: string;
  value: string; // The value to send back to the agent if clicked
  type: 'button' | 'link';
}
```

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
  status: 'draft' | 'review' | 'finalized';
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
        "highlights": ["Château Margaux Visit", "Private Driver", "Gourmet Lunch"],
        "rating": 4.9,
        "tags": ["Luxury", "Red Wine", "History"]
      }
    ]
  },
  "suggestedActions": [
    { "label": "I want to build my own", "value": "start_bespoke_bordeaux", "type": "button" }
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
      "totalPriceEstimate": { "amount": 0, "currency": "USD", "isEstimate": true },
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
    { "label": "Select Reserve Flight", "value": "add_offering_tasting_reserve", "type": "button" },
    { "label": "Select Cave Tour", "value": "add_offering_tour_cave", "type": "button" }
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
      "totalPriceEstimate": { "amount": 480, "currency": "USD", "isEstimate": true },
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
      "added": ["Library Vintage Pour", "Special Request: Meet the winemaker", "Special Request: No blue cheese"],
      "removed": [],
      "updated": ["Total Price Estimate"]
    }
  },
  "suggestedActions": [
    { "label": "Add Lunch", "value": "show_dining_options", "type": "button" },
    { "label": "Finalize Package", "value": "finalize_package", "type": "button" }
  ]
}
```
