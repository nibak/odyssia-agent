# Agent-Backend Integration

The Agent does not store inventory data itself. It acts as an orchestrator that fetches real-time data from the Odyssia Backend (the "Source of Truth").

## 1. Inventory & Discovery API
Used when the user asks for recommendations (e.g., "Red wine in Napa") or searches for a specific place.

### `GET /internal/wineries/search`
**Query Params:**
*   `region`: string (e.g., "Napa Valley")
*   `varietals`: string[] (e.g., ["Cabernet Sauvignon"])
*   `features`: string[] (e.g., ["Cave Tour", "Lunch"])
*   `budget_level`: string (e.g., "luxury")

**Response:**
```json
[
  {
    "id": "loc_domaine_odyssia",
    "name": "Domaine de Odyssia",
    "description": "A hillside estate known for its volcanic soil.",
    "imageUrl": "https://...",
    "rating": 4.8,
    "tags": ["Red Wine", "Views"]
  }
]
```

## 2. Offerings API (The "Menu")
Used when the Agent initializes the **Bespoke Builder**. It needs to know exactly what products (tastings, tours, dining) are available at that specific location to populate the `availableCategories` list.

### `GET /internal/wineries/{id}/offerings`
**Path Params:**
*   `id`: string (e.g., "loc_domaine_odyssia")

**Response:**
```json
{
  "categories": [
    {
      "name": "Tastings",
      "items": [
        { 
          "id": "off_tasting_reserve", 
          "name": "Reserve Flight", 
          "description": "Taste 5 single-vineyard Cabernets.",
          "price": { "amount": 75, "currency": "USD" },
          "duration_minutes": 60
        }
      ]
    },
    {
      "name": "Tours",
      "items": [ ... ]
    }
  ]
}
```

## 3. Pricing & Availability Engine
Used during the **Bespoke Iteration** phase. When a user adds an item, the Agent must verify availability and calculate the total price (including taxes, group discounts, etc.).

### `POST /internal/quotes/calculate`
**Request Payload:**
```json
{
  "locationId": "loc_domaine_odyssia",
  "selectedOfferingIds": ["off_tasting_reserve", "off_tour_cave"],
  "participants": 4,
  "date": "2023-11-15", // Optional if not yet selected
  "specialRequests": ["Meet the winemaker"]
}
```

**Response:**
```json
{
  "totalAmount": 500,
  "currency": "USD",
  "isEstimate": false,
  "isAvailable": true,
  "warnings": [], // e.g. "Only 2 spots left for the Cave Tour"
  "lineItems": [
    { "id": "off_tasting_reserve", "unitPrice": 75, "quantity": 4, "total": 300 }
  ]
}
```

## 4. Execution Flow Example

1.  **User**: "I want to build a custom tour at Domaine de Odyssia."
2.  **Agent Action**:
    *   Extracts entity "Domaine de Odyssia".
    *   Calls `GET /internal/wineries/search?q=Domaine de Odyssia` to get the ID (`loc_domaine_odyssia`).
    *   Calls `GET /internal/wineries/loc_domaine_odyssia/offerings` to get the menu of tastings and tours.
3.  **Agent Response**:
    *   Constructs the `bespoke_builder` JSON response.
    *   Populates `availableCategories` with the data from the Offerings API.
4.  **User**: "Add the Reserve Flight for 4 people."
5.  **Agent Action**:
    *   Calls `POST /internal/quotes/calculate` with `["off_tasting_reserve"]` and `participants: 4`.
    *   Receives total price ($300).
6.  **Agent Response**:
    *   Constructs `bespoke_iteration` JSON response.
    *   Updates `currentDraft.selectedOfferings` and `currentDraft.totalPriceEstimate`.
