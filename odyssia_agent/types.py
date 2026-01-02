
from typing import List, Optional, Union, Dict, Any, Literal
from pydantic import BaseModel, Field

class TravelPackage(BaseModel):
    id: str
    name: str
    description: str
    imageUrl: str
    price: Dict[str, Union[int, str]] = Field(..., description="Amount and currency")
    duration: Dict[str, int] = Field(..., description="Days and nights")
    highlights: List[str]
    rating: Optional[float] = None
    tags: List[str]

class PackageRecommendationPayload(BaseModel):
    title: str
    packages: List[TravelPackage]

class Offering(BaseModel):
    id: str
    name: str
    description: str
    category: Literal['tasting', 'tour', 'dining', 'accommodation', 'transport', 'service']
    price: Optional[Dict[str, Union[int, str]]] = None # Amount and currency
    imageUrl: Optional[str] = None
    attributes: Optional[Dict[str, str]] = None

class SpecialRequest(BaseModel):
    id: str
    description: str
    status: Literal['pending', 'acknowledged', 'unavailable']

class EnquiryOperator(BaseModel):
    name: str
    reason: Optional[str] = None
    hasBespoke: Optional[bool] = None

class EnquirySummary(BaseModel):
    title: str
    message: Optional[str] = None
    summary: str
    operator: EnquiryOperator
    businessCapabilities: List[str]
    matchedRequests: Optional[List[str]] = None
    specialRequests: List[SpecialRequest] = Field(default_factory=list)

class BespokePackage(BaseModel):
    id: str
    name: str
    location: Dict[str, Any] # nested dict for location details
    totalPriceEstimate: Dict[str, Any]
    summary: Optional[str] = None
    businessCapabilities: Optional[List[str]] = None
    selectedOfferings: List[Offering]
    specialRequests: List[SpecialRequest]
    preferences: Dict[str, Any]

class BespokeBuilderPayload(BaseModel):
    status: Literal['draft', 'review', 'finalized', 'enquiry']
    modifications: Optional[Dict[str, List[str]]] = None
    availableCategories: Optional[List[Dict[str, Any]]] = None
    enquiry: Optional[EnquirySummary] = None

class Action(BaseModel):
    label: str
    value: str
    type: Literal['button', 'link']

class AgentResponse(BaseModel):
    id: str
    timestamp: str
    type: Literal['text', 'package_recommendation', 'bespoke_builder', 'bespoke_iteration', 'location_selection']
    message: str
    payload: Optional[Union[PackageRecommendationPayload, BespokeBuilderPayload, List[Dict[str, Any]]]] = None
    suggestedActions: List[Action]
