import json


def main() :
    JSON_PATH = "Original_Dataset-2.json" 
    with open (JSON_PATH, "r") as f:
        data = json.load(f)

    for i, record in enumerate(data) :
        signal_id = record["signal_id"]
        signal = record["signal"]
        
        for count in range (len(signal)) :
            signal[count] = signal[count] * 51.7149
    
    with open("Original_Dataset-2_mmHg.json", "w") as f:
        json.dump(data, f, indent=2)
    

if __name__ == "__main__":
    main()


    


