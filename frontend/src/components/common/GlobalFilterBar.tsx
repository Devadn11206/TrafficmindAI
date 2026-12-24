import { RotateCcw } from 'lucide-react';
import { useGlobalFilters } from '../../context/FilterContext';
import type { Camera, Intersection } from '../../types/traffic';

interface GlobalFilterBarProps {
  intersections: Intersection[];
  cameras: Camera[];
}

export function GlobalFilterBar({ intersections, cameras }: GlobalFilterBarProps) {
  const { filters, setFilter, resetFilters, hasActiveFilters } = useGlobalFilters();

  const filteredCameras = filters.intersectionId
    ? cameras.filter((c) => String(c.intersection_id) === filters.intersectionId)
    : cameras;

  return (
    <div className="bg-white border border-slate-200 rounded-md px-3 py-2 flex flex-wrap items-center gap-2.5">
      <span className="text-[11px] font-semibold text-slate-500 uppercase tracking-wide mr-1">
        Global Filters
      </span>

      <select
        value={filters.intersectionId}
        onChange={(e) => {
          setFilter('intersectionId', e.target.value);
          setFilter('cameraId', '');
        }}
        className="text-xs bg-slate-50 border border-slate-200 rounded px-2 py-1 text-slate-800"
      >
        <option value="">All Intersections</option>
        {intersections.map((i) => (
          <option key={i.id} value={String(i.id)}>
            {i.code} — {i.name}
          </option>
        ))}
      </select>

      <select
        value={filters.cameraId}
        onChange={(e) => setFilter('cameraId', e.target.value)}
        className="text-xs bg-slate-50 border border-slate-200 rounded px-2 py-1 text-slate-800"
      >
        <option value="">All Cameras</option>
        {filteredCameras.map((c) => (
          <option key={c.id} value={String(c.id)}>
            {c.camera_code} — {c.name}
          </option>
        ))}
      </select>

      <input
        type="date"
        value={filters.dateFrom}
        onChange={(e) => setFilter('dateFrom', e.target.value)}
        title="Date From"
        className="text-xs bg-slate-50 border border-slate-200 rounded px-2 py-1 text-slate-800 tabular-nums"
      />
      <span className="text-xs text-slate-400">to</span>
      <input
        type="date"
        value={filters.dateTo}
        onChange={(e) => setFilter('dateTo', e.target.value)}
        title="Date To"
        className="text-xs bg-slate-50 border border-slate-200 rounded px-2 py-1 text-slate-800 tabular-nums"
      />

      {hasActiveFilters && (
        <button
          type="button"
          onClick={resetFilters}
          className="ml-auto inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded border border-slate-200 text-slate-700 hover:bg-slate-100"
        >
          <RotateCcw className="h-3 w-3" />
          <span>Reset Filters</span>
        </button>
      )}
    </div>
  );
}
