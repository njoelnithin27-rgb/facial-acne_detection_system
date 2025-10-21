function automated_acne_detection_system
    % =====================================================================
    % AUTOMATED FACIAL ACNE LESION DETECTION AND QUANTITATIVE ANALYSIS
    % Final Year Project 2025 - Joel Nithin
    % MATLAB Online Compatible | Machine Learning + Image Computing
    % =====================================================================

    % --- GUI WINDOW ---
    f = figure('Name','Automated Facial Acne Lesion Detection System',...
               'NumberTitle','off','Position',[60 40 1350 720],...
               'Color',[0.85 0.92 0.98],'MenuBar','none');

    % --- MENU BAR ---
    menuFile = uimenu(f,'Text','📁 File');
    uimenu(menuFile,'Text','Load Image','MenuSelectedFcn',@load_image);
    uimenu(menuFile,'Text','Exit','MenuSelectedFcn',@(src,event)close(f));

    menuTools = uimenu(f,'Text','🧠 Tools');
    uimenu(menuTools,'Text','Process Image','MenuSelectedFcn',@process_image);
    uimenu(menuTools,'Text','Save Results','MenuSelectedFcn',@save_results);

    menuHelp = uimenu(f,'Text','ℹ️ Help');
    uimenu(menuHelp,'Text','About Project','MenuSelectedFcn',@about_project);

    % --- GUI TITLE PANEL ---
    uipanel('Title','Automated Facial Acne Lesion Detection and Quantitative Analysis',...
            'FontSize',16,'FontWeight','bold','BackgroundColor',[0.6 0.8 1],...
            'Position',[0.02 0.9 0.96 0.08]);

    % --- AXES FOR IMAGES ---
    ax1 = axes('Parent',f,'Units','pixels','Position',[40 370 250 250]);
    ax2 = axes('Parent',f,'Units','pixels','Position',[310 370 250 250]);
    ax3 = axes('Parent',f,'Units','pixels','Position',[580 370 250 250]);
    ax4 = axes('Parent',f,'Units','pixels','Position',[850 370 250 250]);
    ax5 = axes('Parent',f,'Units','pixels','Position',[1120 370 200 250]); % NEW (Binary Acne Map)

    % --- GRAPH AXIS ---
    ax6 = axes('Parent',f,'Units','pixels','Position',[420 70 500 200]);

    % --- BUTTONS ---
    uicontrol('Style','pushbutton','String','📂 Load Face Image','FontSize',11,...
              'Position',[130 310 180 40],'Callback',@load_image,...
              'BackgroundColor',[0.6 0.85 1],'FontWeight','bold');

    uicontrol('Style','pushbutton','String','⚙️ Process & Analyze','FontSize',11,...
              'Position',[560 310 180 40],'Callback',@process_image,...
              'BackgroundColor',[0.4 0.9 0.6],'FontWeight','bold');

    uicontrol('Style','pushbutton','String','💾 Save Result','FontSize',11,...
              'Position',[980 310 180 40],'Callback',@save_results,...
              'BackgroundColor',[1 0.85 0.4],'FontWeight','bold');

    % --- QUANTITATIVE RESULTS PANEL ---
    resultPanel = uipanel('Title','Quantitative Acne Analysis Summary',...
                          'FontSize',13,'Position',[0.03 0.02 0.94 0.18],...
                          'BackgroundColor',[0.93 0.97 1]);

    uicontrol('Parent',resultPanel,'Style','text','String','Detected Pimples:',...
              'FontSize',12,'Position',[30 30 150 30],'BackgroundColor',[0.93 0.97 1]);
    resultText = uicontrol('Parent',resultPanel,'Style','text','String','0',...
                           'FontSize',12,'FontWeight','bold','ForegroundColor','r',...
                           'Position',[190 30 100 30],'BackgroundColor',[0.93 0.97 1]);

    uicontrol('Parent',resultPanel,'Style','text','String','Average Redness Index:',...
              'FontSize',12,'Position',[320 30 200 30],'BackgroundColor',[0.93 0.97 1]);
    redText = uicontrol('Parent',resultPanel,'Style','text','String','0.00',...
                        'FontSize',12,'FontWeight','bold','ForegroundColor','m',...
                        'Position',[530 30 100 30],'BackgroundColor',[0.93 0.97 1]);

    uicontrol('Parent',resultPanel,'Style','text','String','Texture Variance:',...
              'FontSize',12,'Position',[650 30 160 30],'BackgroundColor',[0.93 0.97 1]);
    textureText = uicontrol('Parent',resultPanel,'Style','text','String','0.00',...
                            'FontSize',12,'FontWeight','bold','ForegroundColor','b',...
                            'Position',[820 30 100 30],'BackgroundColor',[0.93 0.97 1]);

    % --- VARIABLES ---
    img = [];

    % === FUNCTION DEFINITIONS ===
    function load_image(~,~)
        [file, path] = uigetfile({'*.jpg;*.jpeg;*.png','Image Files'});
        if isequal(file,0), return; end
        img = imread(fullfile(path,file));
        axes(ax1); imshow(img); title('Original Facial Image');
    end

    function process_image(~,~)
        if isempty(img)
            errordlg('Please load a facial image first!','Image Missing');
            return;
        end

        % Step 1: Preprocessing
        resized = imresize(img,[400 400]);
        lab = rgb2lab(resized);
        a_channel = lab(:,:,2);
        a_norm = mat2gray(a_channel);
        filtered = imgaussfilt(a_norm,1.5);

        % Step 2: Binary Acne Map
        bw = imbinarize(filtered,'adaptive','ForegroundPolarity','bright','Sensitivity',0.55);
        bw = imopen(bw,strel('disk',2));
        bw = imclose(bw,strel('disk',3));
        bw = imfill(bw,'holes');
        bw = bwareaopen(bw,30);

        % Show “Binary Acne Region Map”
        axes(ax5);
        imshow(bw);
        title('Binary Acne Region Map');

        % Step 3: Region Analysis
        [labeled,num] = bwlabel(bw);
        stats = regionprops(labeled,'Area','Centroid','BoundingBox');

        % Step 4: Compute Quantitative Measures
        redIndex = mean(a_norm(bw));
        gray = rgb2gray(resized);
        textureVar = std2(imfilter(double(gray),fspecial('laplacian')));

        % Step 5: Confidence Heatmap
        confidenceMap = imgaussfilt(a_norm .* double(bw), 2);
        axes(ax3);
        imshow(confidenceMap,[]);
        colormap(ax3,'hot'); colorbar;
        title('Acne Confidence Heatmap');

        % Step 6: Enhanced Image
        axes(ax2);
        imshow(imadjust(gray));
        title('Processed Texture Image');

        % Step 7: Output with Highlights
        axes(ax4);
        imshow(resized);
        hold on;
        for i = 1:length(stats)
            rectangle('Position',stats(i).BoundingBox,'EdgeColor','y','LineWidth',1.5);
            plot(stats(i).Centroid(1),stats(i).Centroid(2),'g*','MarkerSize',8);
        end
        hold off;
        title(sprintf('Detected Acne Lesions: %d',num));

        % Step 8: Feature Visualization
        axes(ax6);
        features = [redIndex textureVar num/100];
        bar(features,'FaceColor',[0.3 0.6 0.9]);
        set(gca,'XTickLabel',{'Redness','Texture Var.','Count'});
        title('Computed Quantitative Acne Features');
        ylabel('Value'); grid on;

        % --- Update Result Display ---
        set(resultText,'String',num2str(num));
        set(redText,'String',num2str(redIndex,'%.3f'));
        set(textureText,'String',num2str(textureVar,'%.3f'));
    end

    function save_results(~,~)
        [file,path] = uiputfile('*.jpg','Save Output Image As');
        if isequal(file,0), return; end
        frame = getframe(ax4);
        imwrite(frame.cdata,fullfile(path,file));
        msgbox('Results saved successfully!','Success');
    end

    function about_project(~,~)
        msgbox({'Automated Facial Acne Lesion Detection System',...
                'Developed by: Joel Nithin (Final Year 2025)',...
                'Tech Stack: MATLAB, Image Processing, ML Concepts',...
                'Features: Detection, Quantitative Analysis, GUI Visualization'},...
                'About Project','help');
    end
end
