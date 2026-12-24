import { createContext, useCallback, useContext, useMemo, type ReactNode } from 'react';
import { useSearchParams } from 'react-router-dom';

export interface GlobalFilters {
  intersectionId: string;
  cameraId: string;
  dateFrom: string;
  dateTo: string;
  vehicleClass: string;
  violationCategory: string;
}

interface FilterContextValue {
  filters: GlobalFilters;
  setFilter: <K extends keyof GlobalFilters>(key: K, value: GlobalFilters[K]) => void;
  resetFilters: () => void;
  hasActiveFilters: boolean;
}

const DEFAULT_FILTERS: GlobalFilters = {
  intersectionId: '',
  cameraId: '',
  dateFrom: '',
  dateTo: '',
  vehicleClass: '',
  violationCategory: '',
};

const FilterContext = createContext<FilterContextValue | null>(null);

export function FilterProvider({ children }: { children: ReactNode }) {
  const [searchParams, setSearchParams] = useSearchParams();

  const filters = useMemo<GlobalFilters>(
    () => ({
      intersectionId: searchParams.get('intersection_id') || '',
      cameraId: searchParams.get('camera_id') || '',
      dateFrom: searchParams.get('date_from') || '',
      dateTo: searchParams.get('date_to') || '',
      vehicleClass: searchParams.get('vehicle_class') || '',
      violationCategory: searchParams.get('violation_type') || '',
    }),
    [searchParams]
  );

  const setFilter = useCallback(
    <K extends keyof GlobalFilters>(key: K, value: GlobalFilters[K]) => {
      const paramMap: Record<keyof GlobalFilters, string> = {
        intersectionId: 'intersection_id',
        cameraId: 'camera_id',
        dateFrom: 'date_from',
        dateTo: 'date_to',
        vehicleClass: 'vehicle_class',
        violationCategory: 'violation_type',
      };
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          const pKey = paramMap[key];
          if (value) {
            next.set(pKey, value);
          } else {
            next.delete(pKey);
          }
          return next;
        },
        { replace: true }
      );
    },
    [setSearchParams]
  );

  const resetFilters = useCallback(() => {
    setSearchParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        for (const k of [
          'intersection_id',
          'camera_id',
          'date_from',
          'date_to',
          'vehicle_class',
          'violation_type',
        ]) {
          next.delete(k);
        }
        return next;
      },
      { replace: true }
    );
  }, [setSearchParams]);

  const hasActiveFilters = useMemo(
    () => Object.values(filters).some((v) => v !== ''),
    [filters]
  );

  return (
    <FilterContext.Provider value={{ filters, setFilter, resetFilters, hasActiveFilters }}>
      {children}
    </FilterContext.Provider>
  );
}

export function useGlobalFilters(): FilterContextValue {
  const ctx = useContext(FilterContext);
  if (!ctx) throw new Error('useGlobalFilters must be used inside FilterProvider');
  return ctx;
}

export { DEFAULT_FILTERS };
