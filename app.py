from flask import Flask, render_template, request, jsonify, send_from_directory
import pydicom
import numpy as np
import cv2
from PIL import Image
import os
import io
import base64
import shutil
import zipfile

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output'
app.config['ALLOWED_EXTENSIONS'] = {'dcm'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def dicom_to_image(ds, window_center=None, window_width=None):
    pixel_array = ds.pixel_array
    
    if hasattr(ds, 'WindowCenter') and window_center is None:
        window_center = float(ds.WindowCenter) if hasattr(ds.WindowCenter, '__float__') else float(ds.WindowCenter[0])
    if hasattr(ds, 'WindowWidth') and window_width is None:
        window_width = float(ds.WindowWidth) if hasattr(ds.WindowWidth, '__float__') else float(ds.WindowWidth[0])
    
    if window_center is None or window_width is None:
        window_center = np.mean(pixel_array)
        window_width = np.max(pixel_array) - np.min(pixel_array)
    
    img_min = window_center - window_width / 2
    img_max = window_center + window_width / 2
    
    pixel_array = np.clip(pixel_array, img_min, img_max)
    pixel_array = ((pixel_array - img_min) / (img_max - img_min)) * 255
    pixel_array = pixel_array.astype(np.uint8)
    
    return pixel_array

def image_to_base64(pixel_array):
    img = Image.fromarray(pixel_array)
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_files():
    if 'files' not in request.files:
        return jsonify({'error': 'No files uploaded'}), 400
    
    files = request.files.getlist('files')
    uploaded_files = []
    
    for file in files:
        if file and allowed_file(file.filename):
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            uploaded_files.append(file.filename)
    
    return jsonify({'success': True, 'files': uploaded_files})

@app.route('/api/list_files', methods=['GET'])
def list_files():
    files = []
    for f in os.listdir(app.config['UPLOAD_FOLDER']):
        if f.endswith('.dcm'):
            files.append(f)
    return jsonify({'success': True, 'files': files})

@app.route('/api/preview', methods=['POST'])
def preview_image():
    data = request.json
    filename = data.get('filename')
    window_center = data.get('window_center')
    window_width = data.get('window_width')
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        ds = pydicom.dcmread(filepath)
        pixel_array = dicom_to_image(ds, window_center, window_width)
        img_base64 = image_to_base64(pixel_array)
        
        metadata = {
            'PatientName': str(ds.PatientName) if hasattr(ds, 'PatientName') else '',
            'PatientID': str(ds.PatientID) if hasattr(ds, 'PatientID') else '',
            'StudyDate': str(ds.StudyDate) if hasattr(ds, 'StudyDate') else '',
            'Modality': str(ds.Modality) if hasattr(ds, 'Modality') else '',
            'Manufacturer': str(ds.Manufacturer) if hasattr(ds, 'Manufacturer') else '',
            'PixelSpacing': str(ds.PixelSpacing) if hasattr(ds, 'PixelSpacing') else '',
            'WindowCenter': str(ds.WindowCenter) if hasattr(ds, 'WindowCenter') else '',
            'WindowWidth': str(ds.WindowWidth) if hasattr(ds, 'WindowWidth') else '',
            'Rows': ds.Rows if hasattr(ds, 'Rows') else 0,
            'Columns': ds.Columns if hasattr(ds, 'Columns') else 0,
            'BitsStored': ds.BitsStored if hasattr(ds, 'BitsStored') else 0,
            'SOPInstanceUID': str(ds.SOPInstanceUID) if hasattr(ds, 'SOPInstanceUID') else ''
        }
        
        return jsonify({'success': True, 'image': img_base64, 'metadata': metadata})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/convert', methods=['POST'])
def convert_files():
    data = request.json
    files = data.get('files', [])
    output_format = data.get('format', 'png')
    
    results = []
    output_dir = os.path.join(app.config['OUTPUT_FOLDER'], 'converted')
    os.makedirs(output_dir, exist_ok=True)
    
    for filename in files:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        try:
            ds = pydicom.dcmread(filepath)
            pixel_array = dicom_to_image(ds)
            output_filename = os.path.splitext(filename)[0] + '.' + output_format
            output_path = os.path.join(output_dir, output_filename)
            
            img = Image.fromarray(pixel_array)
            img.save(output_path)
            results.append({'filename': filename, 'status': 'success'})
        except Exception as e:
            results.append({'filename': filename, 'status': 'error', 'error': str(e)})
    
    return jsonify({'success': True, 'results': results})

@app.route('/api/rename', methods=['POST'])
def rename_files():
    data = request.json
    files = data.get('files', [])
    pattern = data.get('pattern', '{patient_id}_{study_date}_{index}')
    
    results = []
    
    for i, filename in enumerate(files):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        try:
            ds = pydicom.dcmread(filepath)
            
            patient_id = str(ds.PatientID) if hasattr(ds, 'PatientID') else 'unknown'
            study_date = str(ds.StudyDate) if hasattr(ds, 'StudyDate') else 'unknown'
            series_date = str(ds.SeriesDate) if hasattr(ds, 'SeriesDate') else ''
            
            new_name = pattern.format(
                patient_id=patient_id,
                study_date=study_date,
                series_date=series_date,
                index=i+1,
                original=os.path.splitext(filename)[0]
            ) + '.dcm'
            
            new_path = os.path.join(app.config['UPLOAD_FOLDER'], new_name)
            os.rename(filepath, new_path)
            results.append({'old_name': filename, 'new_name': new_name, 'status': 'success'})
        except Exception as e:
            results.append({'old_name': filename, 'status': 'error', 'error': str(e)})
    
    return jsonify({'success': True, 'results': results})

@app.route('/api/quality_check', methods=['POST'])
def quality_check():
    data = request.json
    files = data.get('files', [])
    
    results = []
    
    for filename in files:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        try:
            ds = pydicom.dcmread(filepath)
            pixel_array = ds.pixel_array
            
            stats = {
                'filename': filename,
                'resolution': f"{ds.Rows}x{ds.Columns}",
                'mean_intensity': float(np.mean(pixel_array)),
                'std_intensity': float(np.std(pixel_array)),
                'min_intensity': int(np.min(pixel_array)),
                'max_intensity': int(np.max(pixel_array)),
                'noise_level': float(np.std(pixel_array) / np.mean(pixel_array) if np.mean(pixel_array) > 0 else 0),
                'aspect_ratio': float(ds.Rows / ds.Columns),
                'quality': 'good'
            }
            
            if stats['noise_level'] > 0.5:
                stats['quality'] = 'warning'
            if stats['noise_level'] > 1.0:
                stats['quality'] = 'poor'
            
            results.append(stats)
        except Exception as e:
            results.append({'filename': filename, 'error': str(e)})
    
    return jsonify({'success': True, 'results': results})

@app.route('/api/extract_metadata', methods=['POST'])
def extract_metadata():
    data = request.json
    files = data.get('files', [])
    
    all_metadata = []
    
    for filename in files:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        try:
            ds = pydicom.dcmread(filepath)
            metadata = {
                'filename': filename,
                'PatientName': str(ds.PatientName) if hasattr(ds, 'PatientName') else '',
                'PatientID': str(ds.PatientID) if hasattr(ds, 'PatientID') else '',
                'PatientBirthDate': str(ds.PatientBirthDate) if hasattr(ds, 'PatientBirthDate') else '',
                'PatientSex': str(ds.PatientSex) if hasattr(ds, 'PatientSex') else '',
                'StudyDate': str(ds.StudyDate) if hasattr(ds, 'StudyDate') else '',
                'StudyTime': str(ds.StudyTime) if hasattr(ds, 'StudyTime') else '',
                'SeriesDate': str(ds.SeriesDate) if hasattr(ds, 'SeriesDate') else '',
                'SeriesTime': str(ds.SeriesTime) if hasattr(ds, 'SeriesTime') else '',
                'Modality': str(ds.Modality) if hasattr(ds, 'Modality') else '',
                'Manufacturer': str(ds.Manufacturer) if hasattr(ds, 'Manufacturer') else '',
                'InstitutionName': str(ds.InstitutionName) if hasattr(ds, 'InstitutionName') else '',
                'StudyDescription': str(ds.StudyDescription) if hasattr(ds, 'StudyDescription') else '',
                'SeriesDescription': str(ds.SeriesDescription) if hasattr(ds, 'SeriesDescription') else '',
                'Rows': ds.Rows if hasattr(ds, 'Rows') else 0,
                'Columns': ds.Columns if hasattr(ds, 'Columns') else 0,
                'PixelSpacing': str(ds.PixelSpacing) if hasattr(ds, 'PixelSpacing') else '',
                'WindowCenter': str(ds.WindowCenter) if hasattr(ds, 'WindowCenter') else '',
                'WindowWidth': str(ds.WindowWidth) if hasattr(ds, 'WindowWidth') else '',
                'BitsStored': ds.BitsStored if hasattr(ds, 'BitsStored') else 0,
                'SOPInstanceUID': str(ds.SOPInstanceUID) if hasattr(ds, 'SOPInstanceUID') else '',
                'StudyInstanceUID': str(ds.StudyInstanceUID) if hasattr(ds, 'StudyInstanceUID') else '',
                'SeriesInstanceUID': str(ds.SeriesInstanceUID) if hasattr(ds, 'SeriesInstanceUID') else ''
            }
            all_metadata.append(metadata)
        except Exception as e:
            all_metadata.append({'filename': filename, 'error': str(e)})
    
    return jsonify({'success': True, 'metadata': all_metadata})

@app.route('/api/generate_report', methods=['POST'])
def generate_report():
    data = request.json
    metadata = data.get('metadata', [])
    
    report_lines = [
        "========================================",
        "          DICOM检查报告",
        "========================================",
        f"报告生成时间: {data.get('timestamp', '')}",
        f"检查文件数: {len(metadata)}",
        "========================================"
    ]
    
    for i, m in enumerate(metadata):
        report_lines.extend([
            f"\n【文件 {i+1}】{m.get('filename', '')}",
            f"  患者ID: {m.get('PatientID', '')}",
            f"  患者姓名: {m.get('PatientName', '')}",
            f"  检查日期: {m.get('StudyDate', '')}",
            f"  检查类型: {m.get('Modality', '')}",
            f"  设备厂商: {m.get('Manufacturer', '')}",
            f"  图像尺寸: {m.get('Rows', '')} x {m.get('Columns', '')}",
            f"  窗位/窗宽: {m.get('WindowCenter', '')} / {m.get('WindowWidth', '')}"
        ])
    
    report_lines.append("\n========================================")
    report_lines.append("              报告结束")
    report_lines.append("========================================")
    
    report_content = '\n'.join(report_lines)
    
    report_path = os.path.join(app.config['OUTPUT_FOLDER'], 'dicom_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    return jsonify({'success': True, 'report_path': report_path, 'content': report_content})

@app.route('/api/download/<path:filename>')
def download_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename, as_attachment=True)

@app.route('/api/clear_uploads', methods=['POST'])
def clear_uploads():
    for f in os.listdir(app.config['UPLOAD_FOLDER']):
        os.remove(os.path.join(app.config['UPLOAD_FOLDER'], f))
    return jsonify({'success': True})

@app.route('/api/compress', methods=['POST'])
def compress_files():
    data = request.json
    files = data.get('files', [])
    
    zip_path = os.path.join(app.config['OUTPUT_FOLDER'], 'dicom_files.zip')
    with zipfile.ZipFile(zip_path, 'w') as zf:
        for filename in files:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            if os.path.exists(filepath):
                zf.write(filepath, filename)
    
    return jsonify({'success': True, 'zip_path': zip_path})

if __name__ == '__main__':
    app.run(debug=True, port=5004)