export type UserRole = 'admin' | 'operator' | 'reviewer';
export type CameraAngle = 'overview' | 'closeup' | 'hybrid';
export type JobStatus = 'queued' | 'processing' | 'completed' | 'failed';
export type VehicleClass =
  | 'motorcycle'
  | 'scooter'
  | 'car'
  | 'auto_rickshaw'
  | 'bus'
  | 'truck'
  | 'van'
  | 'other';
export type OccupantRole = 'rider' | 'passenger' | 'driver' | 'front_passenger';
export type HelmetStatus = 'worn' | 'not_worn' | 'uncertain' | 'not_applicable';
export type SeatbeltStatus = 'worn' | 'not_worn' | 'uncertain' | 'not_applicable';
export type SignalState = 'red' | 'yellow' | 'green' | 'unknown';
export type ViolationType =
  | 'no_helmet'
  | 'no_seatbelt'
  | 'overspeeding'
  | 'red_light_jump'
  | 'rash_driving'
  | 'wrong_way'
  | 'triple_riding';
export type ReviewStatus = 'pending' | 'approved' | 'rejected' | 'needs_review';
export type EvidenceType =
  | 'full_frame'
  | 'vehicle_crop'
  | 'violation_crop'
  | 'plate_crop'
  | 'video_clip';

export interface GPUStatus {
  cuda_available: boolean;
  device_name: string | null;
  vram_total_gb: number | null;
  use_fp16: boolean;
}

export interface HealthStatusResponse {
  status: string;
  app_name: string;
  environment: string;
  timestamp_utc: string;
  postgres: boolean;
  redis: boolean;
  minio: boolean;
  gpu: GPUStatus;
}

export interface Intersection {
  id: number;
  code: string;
  name: string;
  latitude: number;
  longitude: number;
  city: string;
  timezone: string;
  created_at: string;
}

export interface Camera {
  id: number;
  intersection_id: number;
  camera_code: string;
  name: string;
  stream_url: string | null;
  camera_angle: CameraAngle | string;
  resolution_width: number;
  resolution_height: number;
  fps: number;
  is_active: boolean;
  operational_status: string;
  created_at: string;
}

export interface VehicleTrack {
  id: number;
  track_code: string;
  video_id: number;
  camera_id: number;
  vehicle_class: VehicleClass | string;
  class_confidence: number;
  first_seen_frame: number;
  last_seen_frame: number;
  first_seen_ts: number;
  last_seen_ts: number;
  estimated_speed_kmph: number | null;
  created_at: string;
  registration_number?: string | null;
  plate_status?: string | null;
  violations_count?: number;
  occupants_summary?: string | null;
}

export interface ProcessingJob {
  id: number;
  video_id: number;
  status: JobStatus | string;
  progress_pct: number;
  current_stage: string | null;
  error_message: string | null;
  worker_id: string | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
}

export interface PreviewFrame {
  frame_number: number;
  timestamp_sec: number;
  image_url: string;
}

export interface VideoRecord {
  id: number;
  camera_id: number;
  filename: string;
  storage_path: string;
  thumbnail_path: string | null;
  thumbnail_url: string | null;
  duration_sec: number;
  fps: number;
  width: number;
  height: number;
  file_size_bytes: number;
  media_type?: 'video' | 'image';
  source_image_count?: number;
  annotated_image_url?: string | null;
  recorded_at: string | null;
  uploaded_at: string;
  latest_job: ProcessingJob | null;
}

export interface VideoDetail extends VideoRecord {
  video_url: string | null;
  jobs: ProcessingJob[];
  preview_frames: PreviewFrame[];
}

export interface VideoListResponse {
  total: number;
  items: VideoRecord[];
}

export interface DetectionRead {
  id: number;
  video_id: number;
  track_id: number | null;
  frame_number: number;
  module_name: string;
  label: string;
  confidence: number;
  bbox: number[];
  model_version: string;
}

export interface DetectionListResponse {
  total: number;
  items: DetectionRead[];
}

export interface VideoDetectionSummary {
  video_id: number;
  total_detections: number;
  avg_vehicles_per_frame: number;
  class_counts: Record<string, number>;
  model_version: string | null;
  annotated_video_url: string | null;
}

export interface VehicleObservation {
  id: number;
  track_id: number;
  frame_number: number;
  timestamp_sec: number;
  bbox: number[];
  center_x: number;
  center_y: number;
  confidence: number;
}

export interface VehicleTrackListResponse {
  total: number;
  items: VehicleTrack[];
}

export interface VehicleTrackDetail extends VehicleTrack {
  camera_code?: string | null;
  plate_crop_url?: string | null;
  trajectory_summary: {
    points: number[][];
    total_pixel_displacement: number;
    dominant_vector: number[];
    frame_count: number;
  } | null;
  observations: VehicleObservation[];
  occupants?: Array<{
    id: number;
    occupant_code: string;
    role: string;
    helmet_status: string;
    helmet_confidence?: number | null;
    seatbelt_status?: string;
    seatbelt_confidence?: number | null;
  }>;
  violations?: Array<{
    id: number;
    violation_code: string;
    violation_type: string;
    confidence: number;
    review_status: string;
  }>;
  historical_observations?: Array<{
    track_id: number;
    track_code: string;
    video_id: number;
    camera_id: number;
    ocr_confidence: number | null;
    created_at: string;
    cross_camera_verified: boolean;
  }>;
}

export interface VehicleCountAnalytics {
  total_counted: number;
  by_class: Record<string, number>;
  by_lane: Record<string, number>;
  hourly_series?: Array<{ bucket: string; count: number }>;
}

export interface OverviewAnalytics {
  total_vehicles: number;
  total_counted_crossings: number;
  active_cameras: number;
  total_violations: number;
  potential_violations?: number;
  verified_violations?: number;
  overspeeding_events?: number;
  helmet_compliance_pct: number | null;
  seatbelt_compliance_pct: number | null;
  camera_operational_breakdown?: Record<string, number>;
}

export interface ViolationAnalytics {
  total_violations: number;
  by_type: Record<string, number>;
  by_review_status: Record<string, number>;
  time_trend: Array<{ date: string; count: number }>;
}

export interface TrafficAnalytics {
  total_counted_volume: number;
  hourly_volume: Array<{ hour: string; volume: number }>;
  peak_congestion_hour: string | null;
  avg_throughput_vehicles_per_hour: number;
  avg_speed_kmph: number | null;
  speed_distribution_bins: Record<string, number>;
  camera_health: Array<{
    camera_id: number;
    camera_code: string;
    name: string;
    is_active: boolean;
    operational_status: string;
  }>;
}

export interface RetentionPolicyRead {
  raw_video_days: number;
  evidence_days: number;
}

export interface RetentionCleanupResponse {
  purged_videos: number;
  purged_evidence: number;
  preserved_verified: number;
  cutoff_raw_video: string;
  cutoff_evidence: string;
  dry_run: boolean;
}

export interface OccupantRead {
  id: number;
  track_id: number;
  occupant_code: string;
  role: string;
  helmet_status: string;
  helmet_confidence: number | null;
  seatbelt_status: string;
  seatbelt_confidence: number | null;
}

export interface EvidenceRead {
  id: number;
  violation_id: number;
  evidence_type: string;
  storage_path: string;
  image_url: string | null;
  frame_number: number | null;
  clip_start_sec: number | null;
  clip_end_sec: number | null;
  metadata_json?: Record<string, unknown> | null;
  created_at: string;
}

export interface ViolationRead {
  id: number;
  violation_code: string;
  track_id: number;
  occupant_id: number | null;
  camera_id: number;
  video_id: number;
  violation_type: string;
  registration_number: string | null;
  event_timestamp: string;
  frame_number: number;
  confidence: number;
  estimated_speed_kmph: number | null;
  evidence_status: string;
  review_status: string;
  model_version: string;
  created_at: string;
}

export interface ViolationDetail extends ViolationRead {
  track_code: string | null;
  vehicle_class: string | null;
  occupant: OccupantRead | null;
  evidence_items: EvidenceRead[];
}

export interface ViolationListResponse {
  total: number;
  items: ViolationRead[];
}

export interface ComplianceSummary {
  total_occupants_evaluated: number;
  helmet_worn_count: number;
  helmet_not_worn_count: number;
  helmet_uncertain_count: number;
  helmet_compliance_pct: number | null;
  rider_helmet_compliance_pct?: number | null;
  passenger_helmet_compliance_pct?: number | null;
  seatbelt_worn_count: number;
  seatbelt_not_worn_count: number;
  seatbelt_uncertain_count: number;
  seatbelt_compliance_pct: number | null;
  driver_seatbelt_compliance_pct: number | null;
  passenger_seatbelt_compliance_pct: number | null;
}

export interface NumberPlateRead {
  id: number;
  track_id: number;
  raw_text: string | null;
  normalized_text: string | null;
  ocr_confidence: number | null;
  plate_status: string;
  plate_crop_path: string | null;
  plate_crop_url: string | null;
  is_verified: boolean;
  corrected_text: string | null;
  created_at: string;
}

export interface NumberPlateListResponse {
  total: number;
  items: NumberPlateRead[];
}

export interface CalibrationRead {
  id: number;
  camera_id: number;
  homography_matrix: { matrix?: number[][]; reprojection_error_m?: number };
  reference_points: { image_points?: number[][]; ground_points_m?: number[][] };
  speed_tolerance_kmph: number;
  is_calibrated: boolean;
  calibrated_at: string | null;
}

export interface CameraDetail extends Camera {
  calibration: CalibrationRead | null;
  reference_snapshot_url: string | null;
  signal_roi_coords?: { bbox?: number[]; orientation?: string } | null;
  red_light_grace_sec?: number;
}

export interface ReviewHistoryRead {
  id: number;
  violation_id: number;
  reviewer_id: number;
  reviewer_name: string | null;
  previous_status: string;
  new_status: string;
  corrected_plate: string | null;
  comments: string | null;
  reviewed_at: string;
}

export interface ReviewActionRequest {
  new_status: 'verified' | 'rejected' | 'insufficient_evidence' | 'pending';
  reviewer_id?: number | null;
  corrected_plate?: string | null;
  comments?: string | null;
}

export interface EvidencePackageDetailRead {
  violation_id: number;
  violation_code: string;
  violation_type: string;
  track_id: number;
  track_code: string | null;
  vehicle_class: string | null;
  camera_id: number;
  camera_code: string | null;
  intersection_code: string | null;
  registration_number: string | null;
  estimated_speed_kmph: number | null;
  event_timestamp: string;
  frame_number: number;
  confidence: number;
  review_status: string;
  model_version: string;
  occupant: OccupantRead | null;
  evidence_items: EvidenceRead[];
  review_history: ReviewHistoryRead[];
}

export interface EvidenceListResponse {
  total: number;
  items: EvidencePackageDetailRead[];
}

export interface IncidentReportRead {
  violation_code: string;
  intersection_code: string;
  intersection_name: string;
  camera_code: string;
  camera_name: string;
  event_timestamp_utc: string;
  track_code: string;
  vehicle_class: string;
  registration_number: string | null;
  is_plate_verified: boolean;
  estimated_speed_kmph: number | null;
  violation_type: string;
  confidence: number;
  review_status: string;
  model_version: string;
  evidence_hashes: Record<string, string | null>;
  review_history: ReviewHistoryRead[];
  html_summary: string;
}

export interface UserRead {
  id: number;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  user: UserRead;
}

export interface StreamStatusRead {
  camera_id: number;
  camera_code: string;
  stream_status: string;
  source_url: string | null;
  frames_read: number;
  measured_fps: number;
  reconnect_attempts: number;
  last_error: string | null;
  buffer_size: number;
}

export interface AssistantCitation {
  label: string;
  route: string;
}

export interface AssistantQueryResponse {
  answer: string;
  intent: string;
  metrics: Record<string, unknown>;
  chart_data: Array<{ name: string; value: number }>;
  citations: AssistantCitation[];
  data_source_mode: string;
}

export interface WatchlistEntry {
  id: number;
  plate_number: string;
  reason: string;
  severity: string;
  is_active: boolean;
  notes: string | null;
  created_by: number | null;
  created_at: string;
}

export interface HardNegativesExportResult {
  total_exported: number;
  output_dir: string;
  manifest_path: string;
}

export interface ShiftSummaryReport {
  generated_at_utc: string;
  total_counted_volume: number;
  total_vehicles: number;
  by_class: Record<string, number>;
  peak_congestion_hour: string | null;
  helmet_compliance_pct: number | null;
  seatbelt_compliance_pct: number | null;
  verified_violations: number;
  pending_violations: number;
  violations_by_category: Record<string, number>;
  watchlist_hits: number;
  html_summary: string;
}
