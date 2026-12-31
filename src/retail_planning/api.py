"""Local JSON API for an already fitted, trusted historical demonstration model."""
import argparse
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from .serving import load_bundle,predict_bundle


def response_for(bundle,forecasts,path):
    parsed=urlparse(path)
    query=parse_qs(parsed.query)
    if parsed.path=="/health":
        return 200,{"status":"ok","model":"ridge","as_of":bundle["origin"],"scope":"historical M5 sample demonstration"}
    if parsed.path=="/series":
        return 200,{"series":bundle["ids"],"count":len(bundle["ids"])}
    if parsed.path!="/forecast":
        return 404,{"error":"Use /health, /series or /forecast?series_id=...&horizon=28"}
    sid=query.get("series_id",[None])[0]
    if sid not in bundle["ids"]:
        return 404,{"error":"Unknown series_id; consult /series"}
    try:
        horizon=int(query.get("horizon",["28"])[0])
        if not 1<=horizon<=28:
            raise ValueError()
    except ValueError:
        return 400,{"error":"horizon must be an integer from 1 to 28"}
    selected=forecasts[forecasts.id==sid].sort_values("date").head(horizon)
    return 200,{"series_id":sid,"as_of":bundle["origin"],"model":"ridge",
        "scope":"historical demonstration, not current Walmart sales",
        "forecasts":[{"date":str(row.date.date()),"units":float(row.prediction)} for row in selected.itertuples()]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",default="artifacts/release/forecast_model.joblib")
    parser.add_argument("--port",type=int,default=8502)
    args=parser.parse_args()
    bundle=load_bundle(args.model)
    forecasts=predict_bundle(bundle)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status,payload=response_for(bundle,forecasts,self.path)
            body=json.dumps(payload,allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    print(f"Historical forecast API: http://127.0.0.1:{args.port}",flush=True)
    ThreadingHTTPServer(("127.0.0.1",args.port),Handler).serve_forever()


if __name__=="__main__":
    main()
