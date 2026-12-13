import { useEffect, useState } from "react";
import axios from "axios";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const FALLBACK_METADATA = {
  localities: [
    "Dwarka",
    "Greater Kailash",
    "Lajpat Nagar",
    "Pitampura",
    "Rohini Sector 24",
    "Saket",
    "Vasant Kunj",
    "Other",
  ],
  property_types: ["Apartment", "Builder_Floor"],
  furnishings: ["Furnished", "Semi-Furnished", "Unfurnished"],
  transactions: ["New_Property", "Resale"],
  statuses: ["Almost_ready", "Ready_to_move"],
  metrics: null,
};

function formatOptionLabel(value) {
  return String(value).replace(/_/g, " ");
}

function formatINR(value) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(value);
}

export default function App() {
  const [metadata, setMetadata] = useState(FALLBACK_METADATA);
  const [metadataError, setMetadataError] = useState("");
  const [loadingMetadata, setLoadingMetadata] = useState(true);

  const [formData, setFormData] = useState({
    locality: "Dwarka",
    area: "1200",
    bhk: "3",
    bathroom: "2",
    parking: "1",
    property_type: "Builder_Floor",
    furnishing: "Semi-Furnished",
    transaction: "Resale",
    status: "Ready_to_move",
  });

  const [prediction, setPrediction] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState("");

  useEffect(() => {
    let active = true;
    async function loadMetadata() {
      try {
        const res = await axios.get(`${API_BASE_URL}/metadata`);
        if (!active) return;
        const data = res.data;
        setMetadata(data);
        setFormData((prev) => ({
          ...prev,
          locality: data.localities?.[0] || prev.locality,
          property_type: data.property_types?.[0] || prev.property_type,
          furnishing: data.furnishings?.[0] || prev.furnishing,
          transaction: data.transactions?.[0] || prev.transaction,
          status: data.statuses?.[0] || prev.status,
        }));
        setMetadataError("");
      } catch (err) {
        if (!active) return;
        setMetadataError(
          "Could not load live dropdown metadata from the backend. Ensure FastAPI is running on port 8000 and train.py has been executed."
        );
      } finally {
        if (active) setLoadingMetadata(false);
      }
    }
    loadMetadata();
    return () => {
      active = false;
    };
  }, []);

  function handleChange(e) {
    const { name, value } = e.target;
    setFormData((prev) => ({ ...prev, [name]: value }));
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setPredicting(true);
    setPredictError("");

    try {
      const payload = {
        locality: formData.locality,
        area: Number(formData.area),
        bhk: Number(formData.bhk),
        bathroom: Number(formData.bathroom),
        parking: Number(formData.parking),
        property_type: formData.property_type,
        furnishing: formData.furnishing,
        transaction: formData.transaction,
        status: formData.status,
      };
      const res = await axios.post(`${API_BASE_URL}/predict`, payload);
      setPrediction(res.data);
    } catch (err) {
      const detail =
        err.response?.data?.detail ||
        "Prediction failed. Verify that the FastAPI server is running and the model is trained.";
      setPredictError(typeof detail === "string" ? detail : JSON.stringify(detail));
      setPrediction(null);
    } finally {
      setPredicting(false);
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-blue-50/40 to-indigo-50 px-4 py-10 sm:px-6 lg:px-8">
      <div className="mx-auto max-w-5xl">
        <header className="mb-8 text-center">
          <span className="inline-flex items-center rounded-full bg-indigo-100 px-3 py-1 text-xs font-semibold uppercase tracking-wide text-indigo-700">
            Delhi NCR Real Estate ML
          </span>
          <h1 className="mt-3 text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl">
            Delhi House Price Predictor
          </h1>
          <p className="mt-2 text-sm text-slate-600 sm:text-base">
            Estimate residential property valuations across Delhi localities using a Random Forest regression pipeline.
          </p>
        </header>

        {metadataError && (
          <div className="mb-6 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            {metadataError}
          </div>
        )}

        <div className="grid gap-8 lg:grid-cols-12">
          <form
            onSubmit={handleSubmit}
            className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8 lg:col-span-7"
          >
            <h2 className="mb-6 text-lg font-semibold text-slate-900">
              Property Specifications
            </h2>

            <div className="grid gap-5 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label
                  htmlFor="locality"
                  className="mb-1.5 block text-sm font-medium text-slate-700"
                >
                  Locality
                </label>
                <select
                  id="locality"
                  name="locality"
                  value={formData.locality}
                  onChange={handleChange}
                  disabled={loadingMetadata}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                >
                  {metadata.localities.map((loc) => (
                    <option key={loc} value={loc}>
                      {loc}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="area"
                  className="mb-1.5 block text-sm font-medium text-slate-700"
                >
                  Area (Sq. Ft.)
                </label>
                <input
                  id="area"
                  name="area"
                  type="number"
                  min="100"
                  max="50000"
                  step="10"
                  required
                  value={formData.area}
                  onChange={handleChange}
                  className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                />
              </div>

              <div>
                <label
                  htmlFor="bhk"
                  className="mb-1.5 block text-sm font-medium text-slate-700"
                >
                  BHK
                </label>
                <input
                  id="bhk"
                  name="bhk"
                  type="number"
                  min="1"
                  max="15"
                  required
                  value={formData.bhk}
                  onChange={handleChange}
                  className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                />
              </div>

              <div>
                <label
                  htmlFor="bathroom"
                  className="mb-1.5 block text-sm font-medium text-slate-700"
                >
                  Bathrooms
                </label>
                <input
                  id="bathroom"
                  name="bathroom"
                  type="number"
                  min="1"
                  max="15"
                  required
                  value={formData.bathroom}
                  onChange={handleChange}
                  className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                />
              </div>

              <div>
                <label
                  htmlFor="parking"
                  className="mb-1.5 block text-sm font-medium text-slate-700"
                >
                  Parking Spaces
                </label>
                <input
                  id="parking"
                  name="parking"
                  type="number"
                  min="0"
                  max="15"
                  required
                  value={formData.parking}
                  onChange={handleChange}
                  className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                />
              </div>

              <div>
                <label
                  htmlFor="property_type"
                  className="mb-1.5 block text-sm font-medium text-slate-700"
                >
                  Property Type
                </label>
                <select
                  id="property_type"
                  name="property_type"
                  value={formData.property_type}
                  onChange={handleChange}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                >
                  {metadata.property_types.map((type) => (
                    <option key={type} value={type}>
                      {formatOptionLabel(type)}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="furnishing"
                  className="mb-1.5 block text-sm font-medium text-slate-700"
                >
                  Furnishing
                </label>
                <select
                  id="furnishing"
                  name="furnishing"
                  value={formData.furnishing}
                  onChange={handleChange}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                >
                  {metadata.furnishings.map((item) => (
                    <option key={item} value={item}>
                      {formatOptionLabel(item)}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="transaction"
                  className="mb-1.5 block text-sm font-medium text-slate-700"
                >
                  Transaction Type
                </label>
                <select
                  id="transaction"
                  name="transaction"
                  value={formData.transaction}
                  onChange={handleChange}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                >
                  {metadata.transactions.map((item) => (
                    <option key={item} value={item}>
                      {formatOptionLabel(item)}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="status"
                  className="mb-1.5 block text-sm font-medium text-slate-700"
                >
                  Construction Status
                </label>
                <select
                  id="status"
                  name="status"
                  value={formData.status}
                  onChange={handleChange}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                >
                  {metadata.statuses.map((item) => (
                    <option key={item} value={item}>
                      {formatOptionLabel(item)}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <button
              type="submit"
              disabled={predicting}
              className="mt-7 w-full rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {predicting ? "Estimating Valuation..." : "Predict House Price"}
            </button>

            {predictError && (
              <p className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-700">
                {predictError}
              </p>
            )}
          </form>

          <aside className="flex flex-col gap-6 lg:col-span-5">
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
              <h2 className="text-lg font-semibold text-slate-900">
                Estimated Valuation
              </h2>

              {prediction ? (
                <div className="mt-5 space-y-5">
                  <div className="rounded-xl bg-indigo-50 p-5">
                    <p className="text-xs font-medium uppercase tracking-wider text-indigo-700">
                      Predicted Price (INR)
                    </p>
                    <p className="mt-1 text-3xl font-bold text-indigo-950">
                      {formatINR(prediction.price_inr)}
                    </p>
                  </div>

                  <div className="grid grid-cols-2 gap-4">
                    <div className="rounded-xl border border-slate-100 bg-slate-50 p-4">
                      <p className="text-xs font-medium text-slate-500">In Lakhs</p>
                      <p className="mt-1 text-xl font-semibold text-slate-900">
                        ₹{prediction.price_lakhs.toFixed(2)} L
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-100 bg-slate-50 p-4">
                      <p className="text-xs font-medium text-slate-500">In Crores</p>
                      <p className="mt-1 text-xl font-semibold text-slate-900">
                        ₹{prediction.price_crores.toFixed(2)} Cr
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center justify-between border-t border-slate-100 pt-4 text-sm">
                    <span className="text-slate-500">Estimated Rate</span>
                    <span className="font-semibold text-slate-800">
                      {formatINR(prediction.price_per_sqft_inr)} / sq. ft.
                    </span>
                  </div>
                </div>
              ) : (
                <div className="mt-6 rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-8 text-center">
                  <p className="text-sm text-slate-500">
                    Fill in the property details and click{" "}
                    <span className="font-medium text-slate-700">
                      Predict House Price
                    </span>{" "}
                    to view the estimated market valuation.
                  </p>
                </div>
              )}
            </div>

            {metadata.metrics && (
              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <h3 className="text-sm font-semibold text-slate-900">
                  Model Performance (Test Split)
                </h3>
                <dl className="mt-4 grid grid-cols-2 gap-4 text-sm">
                  <div>
                    <dt className="text-slate-500">R² Score</dt>
                    <dd className="mt-0.5 font-semibold text-slate-900">
                      {metadata.metrics.r2_score}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Mean Absolute Error</dt>
                    <dd className="mt-0.5 font-semibold text-slate-900">
                      {formatINR(metadata.metrics.mae_inr)}
                    </dd>
                  </div>
                </dl>
              </div>
            )}
          </aside>
        </div>
      </div>
    </div>
  );
}
