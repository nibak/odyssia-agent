# Database Schema Design

To support the requirements of storing conversation history and referencing past sessions, we need a robust schema. This design assumes a relational database (like PostgreSQL) which supports JSONB for flexible payload storage, or a NoSQL database (like MongoDB).

## 1. Users
Stores user identity and global preferences.

```sql
CREATE TABLE users (
  id UUID PRIMARY KEY,
  email VARCHAR(255) UNIQUE NOT NULL,
  name VARCHAR(255),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  -- Global preferences can be stored here
  preferences JSONB -- { "currency": "USD", "favorite_varietal": "Pinot Noir" }
);
```

## 2. Sessions (Conversations)
Represents a single thread of conversation. This allows users to reference past conversations.

```sql
CREATE TABLE sessions (
  id UUID PRIMARY KEY,
  user_id UUID REFERENCES users(id),
  title VARCHAR(255), -- Auto-generated summary of the chat, e.g., "Napa Valley Trip"
  status VARCHAR(50), -- 'active', 'archived'
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  last_activity_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

## 3. Messages
Stores the actual interaction history. **Crucially**, this table must store the structured `payload` so that the rich UI (Recommendations, Bespoke Builders) can be re-rendered when the user views history.

```sql
CREATE TABLE messages (
  id UUID PRIMARY KEY,
  session_id UUID REFERENCES sessions(id),
  sender VARCHAR(50), -- 'user' or 'agent'
  
  -- The type of message, matching the Response Structure Design
  -- 'text', 'package_recommendation', 'bespoke_builder', 'bespoke_iteration'
  message_type VARCHAR(50) NOT NULL,
  
  -- The conversational text
  content TEXT,
  
  -- The structured data for dynamic UI. 
  -- Stored as JSONB in Postgres to allow querying and flexibility.
  payload JSONB, 
  
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### Example Message Record (Bespoke Iteration)

```json
{
  "id": "msg_123",
  "session_id": "sess_abc",
  "sender": "agent",
  "message_type": "bespoke_iteration",
  "content": "I've added the Library Vintage Pour to your itinerary...",
  "payload": {
    "status": "draft",
    "currentDraft": { ... }, // The full bespoke package object (e.g. for Domaine de Odyssia)
    "modifications": { ... }
  },
  "created_at": "2023-10-27T10:07:00Z"
}
```

## 4. Bespoke Drafts (Optional / Advanced)
While the `messages` table stores the *history* of the draft at each point in time (snapshots), you might want a dedicated table for the *current active state* of a bespoke package being built, to make it easier for the backend to retrieve and modify without parsing the last message.

```sql
CREATE TABLE bespoke_drafts (
  id UUID PRIMARY KEY,
  session_id UUID REFERENCES sessions(id),
  user_id UUID REFERENCES users(id),
  
  -- The current state of the package
  name VARCHAR(255),
  location_id VARCHAR(255), -- e.g., "loc_domaine_odyssia"
  status VARCHAR(50), -- 'draft', 'finalized', 'booked'
  
  -- The full current configuration
  data JSONB, -- { "selectedOfferings": [...], "preferences": [...] }
  
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

## Workflow for History Retrieval

1.  **Fetch Sessions**: `SELECT * FROM sessions WHERE user_id = ? ORDER BY last_activity_at DESC`
2.  **Fetch Chat**: `SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC`
3.  **Render UI**: The frontend iterates through the messages.
    *   If `message_type == 'text'`, render a chat bubble.
    *   If `message_type == 'bespoke_iteration'`, use the `payload` to render the interactive Bespoke Builder card.
    *   *Note*: For history, you might want to render past bespoke builders in a "read-only" state, showing what the draft looked like at that moment.

## Benefits of this Approach
*   **Full Fidelity**: You don't just store text; you store the exact state of the UI widgets.
*   **Time Travel**: You can see how a bespoke package evolved over time because every iteration is saved as a snapshot in the `messages` table.
*   **Searchable**: Using JSONB allows you to query inside the payloads (e.g., "Find all chats where I looked at 'Pinot Noir'").
